import torch
import numpy as np
from argparse import Namespace
from scene.scene_model import SceneModel, SceneModel_a
from poses.matcher import Matcher
from fused_ssim import fused_ssim
from fused_loss import fused_loss

# for MEI
import time
import cv2
from scene.keyframe import Keyframe
from scene.optimizers import BaseAdam, SparseGaussianAdam
import torch.nn.functional as F
from utils import (
    RGB2SH,
    depth2points,
    focal2fov,
    get_lapla_norm,
    getProjectionMatrix,
    inverse_sigmoid,
    align_poses,
    make_torch_sampler,
    psnr,
    rotation_distance,
    # for MEI
    merge_mask,
    mask2index,
    index2mask,
    mask2bytes,
    bytes2mask,
    resize_image
)
from queue import Queue
import gc


class EOESceneModel(SceneModel):
    '''
    edge scene model in edge-only & gaussian-based mode

    send Gaussians
    '''
    def __init__(
        self,
        width: int,
        height: int,
        args: Namespace,
        param_queue: Queue,
        matcher: Matcher = None,
        inference_mode: bool = False,
    ):
        self.args = args
        self.param_queue = param_queue
        self.kf_pick_type = "random"
        self.sync_interval = args.sync_interval
        self.gaussian_mask = None
        self.first_loop = True

        super().__init__(width, height, args, matcher, inference_mode)
    
    def pack_params(self, gaussian_mask=None):
        params_dict = {}

        # params of basic info
        params_dict["message_type"] = 'gaussians'

        # params of Gaussians
        for key, gaussian_param in self.optimizer.params.items():
            if (not self.args.retrain_sh) or key != 'f_rest':
                params_dict[key] = gaussian_param['val'][gaussian_mask] if gaussian_mask is not None else gaussian_param['val']

        return params_dict
    
    def send_params(self, iter_id):
        if self.n_active_gaussians == 0:
            return
        with self.lock:
            params_dict = self.pack_params(gaussian_mask=self.gaussian_mask)
        self.param_queue.put(params_dict)
        print(f"Edge: Iteration {iter_id}, Gaussian point cloud put into send queue, size: {params_dict['xyz'].shape[0]}")
    
    def optimization_loop(self, n_iters: int, run_until_interupt: bool = False):
        super().optimization_loop(n_iters, run_until_interupt)

        added_frames = len(self.keyframes)
        if added_frames % self.sync_interval == 0 and not self.first_loop:
            self.send_params(len(self.keyframes))
        self.first_loop = False
    
    def render_from_id(
        self,
        keyframe_id,
        pyr_lvl=0,
        scaling_modifier=1,
        bg=torch.zeros(3, device="cuda"),
        use_exposure=False # True
    ):
        """
        Render the scene from a given keyframe id at a specified resolution level (pyr_lvl).
        Applies the exposure matrix of the keyframe to the rendered image.
        """
        keyframe = self.keyframes[keyframe_id]
        torch.cuda.nvtx.range_push("GS -- get Rt")
        view_matrix = keyframe.get_Rt().transpose(0, 1)
        torch.cuda.nvtx.range_pop()
        scale = 2**pyr_lvl
        width, height = self.width // scale, self.height // scale
        render_pkg = self.render(width, height, view_matrix, scaling_modifier, bg)
        # TEST: no exposure
        torch.cuda.nvtx.range_push("GS -- apply exposure")
        if use_exposure:
            render_pkg["render"] = (
                keyframe.exposure[:3, :3] @ render_pkg["render"].view(3, -1)
            ) + keyframe.exposure[:3, 3, None]
        torch.cuda.nvtx.range_pop()
        render_pkg["render"] = render_pkg["render"].clamp(0, 1).view(3, height, width)

        # update gaussian_mask
        if self.n_active_gaussians > 0:
            self.gaussian_mask = render_pkg["visibility_filter"].clone().detach()

        return render_pkg
    

class MEMKeyframe(Keyframe):
    def __init__(
        self,
        info,
        height,
        width,
        image_bytes,
        idepth_pyr0,
        Rt,
        index, 
        f,
        args,
        inference_mode: bool = False
    ):
        '''
        keyframe on mobile end

        only support basic rendering and training functions
        '''
        self.index = index

        self.height = height
        self.width = width
        self.centre = torch.tensor(
            [(width - 1) / 2, (height - 1) / 2], device="cuda"
        )
        self.f = f

        self.depth_loss_weight = args.depth_loss_weight_init
        self.depth_loss_weight_decay = args.depth_loss_weight_decay

        init_pyr_lvl = args.pyr_levels
        self.pyr_lvl = init_pyr_lvl - 1
        self.mask_pyr = None
        self.image_pyr = [
            self.bytes2pyr(image_bytes, args.downsampling, args.img_size, args.crop_edge)
        ]  # [image_pyr0.clone()]
        self.idepth_pyr = [idepth_pyr0.clone()]

        for _ in range(init_pyr_lvl - 1):
            self.image_pyr.append(F.avg_pool2d(self.image_pyr[-1], 2))
            self.idepth_pyr.append(F.avg_pool2d(self.idepth_pyr[-1], 2))

        self.latest_invdepth = None
        self.desc_kpts = None
        self.info = info
        self.is_test = info["is_test"]

        self.use_fused_Rt = args.use_fast_backend

        # Optimizable parameters
        self.rW2C = torch.nn.Parameter(Rt[:3, :2].clone())
        self.tW2C = torch.nn.Parameter(Rt[:3, 3].clone())
        self.depth_scale = torch.nn.Parameter(torch.ones(1, device="cuda"))
        self.depth_offset = torch.nn.Parameter(torch.zeros(1, device="cuda"))

        # Optimizer
        if not inference_mode: # Only create optimizer in training mode
            params = {
                "rW2C": {"val": self.rW2C, "lr": args.lr_poses},
                "tW2C": {"val": self.tW2C, "lr": args.lr_poses},
                "depth_scale": {
                    "val": self.depth_scale,
                    "lr": args.lr_depth_scale_offset,
                },
                "depth_offset": {
                    "val": self.depth_offset,
                    "lr": args.lr_depth_scale_offset,
                },
            }
            # if not info["is_test"]:
            #     params["exposure"] = {"val": self.exposure, "lr": args.lr_exposure}  # NOTE: do not need exposure currently
            self.optimizer = BaseAdam(params, betas=(0.8, 0.99))
            self.num_steps = 0
        
        self.approx_centre = -Rt[:3, :3].T @ Rt[:3, 3]
        self.is_released = False
    
    def to(self, device: str):
        if self.is_released or self.device.type == device:
            return
        for i in range(len(self.image_pyr)):
            self.image_pyr[i] = self.image_pyr[i].to(device)
            if self.idepth_pyr is not None:
                self.idepth_pyr[i] = self.idepth_pyr[i].to(device)
            if self.mask_pyr is not None:
                self.mask_pyr[i] = self.mask_pyr[i].to(device)
    
    def release(self):
        delattr(self, 'image_pyr')
        delattr(self, 'idepth_pyr')
        delattr(self, 'rW2C')
        delattr(self, 'tW2C')
        delattr(self, 'depth_scale')
        delattr(self, 'depth_offset')

        gc.collect()
        torch.cuda.empty_cache()
        self.is_released = True

    @torch.no_grad()
    def step(self):
        # Optimizer step
        self.optimizer.step()
        self.depth_loss_weight *= self.depth_loss_weight_decay
        self.num_steps += 1
        # decrement pyr_lvl
        if self.num_steps % 5 == 0:
            if self.pyr_lvl > 0:
                self.image_pyr.pop()
                if self.mask_pyr is not None:
                    self.mask_pyr.pop()
                if self.idepth_pyr is not None:
                    self.idepth_pyr.pop()
                self.pyr_lvl -= 1
    
    def bytes2pyr(self, image_bytes: bytes, downsampling, long_edge_size, crop_edge):
        image, _ = resize_image(image_bytes, downsampling, long_edge_size, crop_edge)
        return image.cuda()


class MEMSceneModel(SceneModel_a):
    def __init__(
        self,
        width: int,
        height: int,
        args: Namespace,
        param_queue: Queue,
        matcher: Matcher = None,
        inference_mode: bool = False,
    ):
        self.args = args
        self.param_queue = param_queue

        super().__init__(width, height, args, matcher, inference_mode)

        self.f = -1

        # for MEI
        self.image_bytes_cache = {}
        self.current_training_trace = []
        self.kf_pick_type = "follow_plan"
        self.optimization_stall = True

        self.max_kept_keyframes = args.max_kept_keyframes
        assert self.max_kept_keyframes > args.window_size, "max_kept_keyframes should be larger than window_size"
    
    def unpack_new_params(self, params_dict):
        info = {"name": params_dict["name"], "is_test": params_dict["is_test"]}
        if 'gt_Rt' in params_dict:
            info['Rt'] = params_dict['gt_Rt'] 
        new_keyframe = MEMKeyframe(
            info,
            self.height,
            self.width,
            self.image_bytes_cache[params_dict["name"]],
            params_dict["idepth_pyr0"].float(),
            params_dict["Rt"],
            len(self.keyframes),
            params_dict["f"],
            self.args
        )
        if self.f > 0:
            self.add_keyframe(new_keyframe)
        else:
            self.add_keyframe(new_keyframe, f=params_dict["f"][0])
        if len(self.keyframes) == self.args.num_keyframes_miniba_bootstrap:
            self.optimization_stall = False
        
        if len(self.keyframes) >= self.max_kept_keyframes:
            self.keyframes[len(self.keyframes) - self.max_kept_keyframes].release()
        
        self.current_training_trace = params_dict['training_trace']
        
        new_gaussians = {
            "xyz": params_dict["xyz"].detach(),
            "f_dc": params_dict["f_dc"].detach(),
            "opacity": params_dict["opacity"].detach(),
            "scaling": params_dict["scaling"].detach(),
        }
        num_new_gaussians = new_gaussians['xyz'].shape[0]
        f_rest = torch.zeros(
            num_new_gaussians,
            (self.max_sh_degree + 1) * (self.max_sh_degree + 1) - 1,
            3,
            device="cuda",
        )
        rots = torch.zeros(num_new_gaussians, 4, device="cuda")
        rots[:, 0] = 1
        new_gaussians['f_rest'] = f_rest
        new_gaussians['rotation'] = rots
        if 'gs_mask' in params_dict:
            valid_gs_mask = torch.tensor(bytes2mask(params_dict['gs_mask']), device='cuda')
        else:
            valid_gs_mask = torch.ones(self.xyz.shape[0], device='cuda', dtype=torch.bool)
        if self.xyz.shape[0] > 0:
            valid_gs_mask = valid_gs_mask[:self.xyz.shape[0]]
        
        self.optimizer.add_and_prune(new_gaussians, valid_gs_mask)
    
    def unpack_history_params(self, params_dict):
        if 'kf_id' in params_dict:
            for i in range(len(params_dict['kf_id'])):
                fixed_kf_id = params_dict['kf_id'][i]
                fixed_Rt = params_dict['Rt'][i]
                self.keyframes[fixed_kf_id].rW2C = torch.nn.Parameter(fixed_Rt[:3, :2].clone())
                self.keyframes[fixed_kf_id].tW2C = torch.nn.Parameter(fixed_Rt[:3, 3].clone())
        
        if 'gs_mask' in params_dict:
            valid_gs_mask = torch.tensor(bytes2mask(params_dict['gs_mask']), device='cuda')[:self.xyz.shape[0]]
            self.optimizer.add_and_prune(self.make_dummy_ext_tensor(), valid_gs_mask)
        
        delta_keys = ['xyz', 'scaling', 'opacity', 'rotation']
        for key in delta_keys:
            if key in params_dict:
                with torch.no_grad():
                    delta_idx = params_dict[key + '_index']
                    real_delta = params_dict[key].float()
                    delta_mask = index2mask(delta_idx, self.xyz.shape[0])
                    self.optimizer.params[key]['val'][delta_mask] = real_delta
    
    def receive_params(self, params_dict) -> bool:
        if params_dict['message_type'] == 'info' and params_dict['info'] == 'end':
            print("Mobile: Received end signal")
            return True
        if params_dict['message_type'] == 'new_param':
            self.unpack_new_params(params_dict)
            print(f"Mobile: Parameters for keyframe {len(self.keyframes)} received, number of Gaussians: {self.n_active_gaussians}")
        elif params_dict['message_type'] == 'history_param':
            self.unpack_history_params(params_dict)
            print(f"Mobile: After reconstructing {len(self.keyframes)} frames, fixed historical parameters received")
        return False
    
    def optimization_idx(self, iter_in_loop, finetuning=False, pick_type='random'):
        if finetuning:
            return np.random.choice(self.active_frames_gpu)
        if pick_type == 'random':
            if (
                np.random.rand() > self.use_last_frame_proba
                or self.last_trained_id == -1
                or finetuning
            ):
                keyframe_id = np.random.choice(self.active_frames_gpu)
            else:
                keyframe_id = -1
            return keyframe_id
        elif pick_type == 'slide-window':
            import random
            window_size = self.window_size
            num_kf = len(self.active_frames_gpu)
            if num_kf <= window_size:
                return self.optimization_idx(iter_in_loop, finetuning)
            else:
                if (
                    np.random.rand() > self.use_last_frame_proba
                    or self.last_trained_id == -1
                    or finetuning
                ):
                    keyframe_id = -random.randint(2, window_size + 1)
                else:
                    keyframe_id = -1
                return keyframe_id
        elif pick_type == 'follow_plan':
            return self.current_training_trace[iter_in_loop]
        else:
            raise NotImplementedError(f"Unknown pick_type: {pick_type}")
    
    def optimization_loop(self, n_iters: int, run_until_interupt: bool = False):
        SceneModel.optimization_loop(self, n_iters, run_until_interupt)
    
    def run(self):
        is_done = False
        while not is_done:
            if len(self.image_bytes_cache) > 0 and not self.param_queue.empty():
                params_dict = self.param_queue.get()
                is_done = self.receive_params(params_dict)
                if params_dict['message_type'] == 'new_param' and not self.optimization_stall:
                    self.optimization_loop(len(self.current_training_trace))
                    print(f"Mobile: After acquiring frame {len(self.keyframes)}, performing optimization")
                    ## test preview
                    if self.args.test_preview:
                        self.test_preview(save_path=None)
            else:
                time.sleep(0.01)

class MEESceneModel(SceneModel_a):
    def __init__(
        self,
        width: int,
        height: int,
        args: Namespace,
        param_queue: Queue,
        matcher: Matcher = None,
        inference_mode: bool = False,
    ):
        '''
        edge scene model for mobile-edge mode

        send params of new captured frames and fixed history
        '''
        self.args = args
        
        self.param_queue = param_queue

        super().__init__(width, height, args, matcher, inference_mode)

        # for MEI
        self.prune_mask = None
        self.is_prune_mask_sent = True
        self.fix_kf_id = []
        self.current_training_trace = []
        self.kf_pick_type = "follow_plan"

    def pack_new_params(self, kf_id, raw_gaussians, gs_mask=None):
        '''
        pack params of new captured keyframe
        include:
            - keyframe
                - info / pose / idepth
            - gaussians
                - xyz / f_dc / opacity / scaling
                - mask(optional)
        '''
        params_dict = {'message_type': 'new_param'}
        new_keyframe = self.keyframes[kf_id]

        # data of keyframe
        params_dict['kf_id'] = kf_id
        params_dict['name'] = new_keyframe.info['name']
        params_dict['is_test'] = new_keyframe.is_test
        params_dict['Rt'] = new_keyframe.get_Rt()
        params_dict['f'] = new_keyframe.f
        params_dict['idepth_pyr0'] = new_keyframe.idepth_pyr[0].half()
        params_dict['training_trace'] = self.current_training_trace
        if 'Rt' in new_keyframe.info:
            params_dict['gt_Rt'] = new_keyframe.info['Rt']

        # data of gaussians
        for key, gaussian_param in raw_gaussians.items():
            params_dict[key] = gaussian_param
        if gs_mask is not None:
            gs_mask_bytes = mask2bytes(gs_mask.detach().cpu().numpy())
            params_dict['gs_mask'] = gs_mask_bytes

        return params_dict
    
    def send_new_params(self, kf_id, raw_gaussians, gs_mask):
        params_dict = self.pack_new_params(kf_id, raw_gaussians, gs_mask)
        self.param_queue.put(params_dict)
        print(f"Edge: Parameters for keyframe {kf_id} put into send queue")
    
    def pack_history_params(self, gaussian_delta, gs_mask=None):
        '''
        pack params of fixed history
        include:
            - keyframe
                - id / pose
            - gaussians
                - quanted delta of xyz / scaling / rotation / opacity
                - mask(optional)
        '''
        if gaussian_delta is None and gs_mask is None:
            return None

        params_dict = {"message_type": "history_param"}

        if gaussian_delta is not None:
            # data of keyframe
            params_dict['kf_id'] = self.fix_kf_id
            Rt_fixed = []
            for i in self.fix_kf_id:
                keyframe = self.keyframes[i]
                Rt_fixed.append(keyframe.get_Rt())
            params_dict['Rt'] = Rt_fixed
            # data of gaussians
            for key, gaussian_param in gaussian_delta.items():
                params_dict[key] = gaussian_param

        if gs_mask is not None:
            gs_mask_bytes = mask2bytes(gs_mask.detach().cpu().numpy())
            params_dict['gs_mask'] = gs_mask_bytes

        return params_dict
    
    def send_history_params(self, gaussian_delta):
        if len(self.fix_kf_id) == 0 and self.is_prune_mask_sent:
            return
        gs_mask = None
        if not self.is_prune_mask_sent:
            gs_mask = self.prune_mask
            self.is_prune_mask_sent = True
        params_dict = self.pack_history_params(gaussian_delta, gs_mask=gs_mask)
        if params_dict is not None:
            self.param_queue.put(params_dict)
            print(f"Edge: After reconstructing frame {len(self.keyframes)}, fixed historical parameters put into send queue")
    
    @torch.no_grad()
    def add_new_gaussians(self, keyframe_id: int = -1):
        """Use the given keyframe to add new Gaussians to the scene model."""
        keyframe = self.keyframes[keyframe_id]
        ## align the keyframe's depth
        if keyframe.desc_kpts.has_pt3d.sum() == 0:
            keyframe.update_3dpts(self.keyframes)
        keyframe.align_depth()

        # Skip if the keyframe is a test keyframe
        if keyframe.info["is_test"]:
            return

        ## Get the pixel-wise probability to add a Gaussian
        torch.cuda.nvtx.range_push("Get lapla mask")
        img = keyframe.image_pyr[0]
        img = F.avg_pool2d(img, 2)
        img = F.interpolate(
            img[None], (self.height, self.width), mode="bilinear", align_corners=True
        )[0]
        init_proba = get_lapla_norm(img, self.disc_kernel) # eq. 1

        if keyframe.mask_pyr is not None:
            dilated_mask = (
                F.conv2d(
                    keyframe.mask_pyr[0][None].float(), self.disc_kernel, padding="same"
                )[0, 0]
                >= 0.99
            )
            init_proba *= dilated_mask

        ## Compute the penalty based on the rendering from the new keyframe's point of view
        penalty = 0
        rendered_depth = None
        if self.xyz.shape[0] > 0:
            render_pkg = self.render_from_id(keyframe_id)
            render = render_pkg["render"]
            rendered_depth = 1 / render_pkg["invdepth"][0].clamp_min(1e-8)
            penalty = get_lapla_norm(render, self.disc_kernel)

        ## Define which pixels should become Gaussians
        init_proba *= self.init_proba_scaler
        penalty *= self.init_proba_scaler
        sample_mask = torch.rand_like(init_proba) < init_proba - penalty # eq. 3

        sampled_uv = self.uv[sample_mask]
        torch.cuda.nvtx.range_pop()

        ## Initialize positions
        # Get the samples' depth with guided stereo matching
        prev_KFs = self.get_prev_keyframes(
            self.guided_mvs.n_cams + 1, update_3dpts=False
        )
        for i, prev_keyframe in enumerate(prev_KFs):
            if keyframe.index == prev_keyframe.index:
                prev_KFs.pop(i)
                break
        depth, accurate_mask = self.guided_mvs(sampled_uv, keyframe, prev_KFs)
        valid_mask = (keyframe.sample_conf(sampled_uv) > 0.5) * (depth > 1e-6)
        sample_mask[sample_mask.clone()] = valid_mask
        depth = depth[valid_mask]
        sampled_uv = sampled_uv[valid_mask]
        accurate_mask = accurate_mask[valid_mask]

        # Remove Gaussians that are coarser than the newpoints
        if len(self.xyz) > 0:
            main_gaussians_map = render_pkg["mainGaussID"]
            accurate_sample_mask = sample_mask.clone()
            accurate_sample_mask[accurate_sample_mask.clone()] = accurate_mask
            selected_main_gaussians = main_gaussians_map[:, accurate_sample_mask]
            ids, counts = torch.unique(
                selected_main_gaussians[selected_main_gaussians >= 0],
                return_counts=True,
            )
            valid_gs_mask = torch.ones_like(self.xyz[:, 0], dtype=torch.bool)
            valid_gs_mask[ids] = counts < 10
            gs_mask_1 = valid_gs_mask.clone()
            with self.lock:
                self.optimizer.add_and_prune(
                    self.make_dummy_ext_tensor(), valid_gs_mask
                )
            render_pkg = self.render_from_id(keyframe_id)
            rendered_depth = 1 / render_pkg["invdepth"][0].clamp_min(1e-8)

        # Check for occlusions
        if rendered_depth is not None:
            valid_mask = depth < rendered_depth[sample_mask]
            sample_mask[sample_mask.clone()] = valid_mask
            depth = depth[valid_mask]
            sampled_uv = sampled_uv[valid_mask]
            accurate_mask = accurate_mask[valid_mask]

        # Get the samples' 3D positions
        new_pts = depth2points(sampled_uv, depth.unsqueeze(-1), self.f, self.centre)
        new_pts = (new_pts - keyframe.get_t()) @ keyframe.get_R()
        # Add points from matching
        match_pts = keyframe.desc_kpts.pts3d[keyframe.desc_kpts.has_pt3d]
        new_pts = torch.cat([new_pts, match_pts], dim=0)

        ## Initialize Colour
        f_dc = img[:, sample_mask]
        match_sampler = keyframe.desc_kpts.kpts[keyframe.desc_kpts.has_pt3d]
        match_sampler = make_torch_sampler(match_sampler, self.width, self.height)
        match_colors = F.grid_sample(
            img[None],
            match_sampler[None, None],
            mode="bilinear",
            align_corners=True,
        ).view(3, -1)
        f_dc = torch.cat([f_dc, match_colors], dim=1)
        f_dc = RGB2SH(f_dc.permute(1, 0).unsqueeze(1))

        ## Initialize Scales
        sampled_init_proba = init_proba[sample_mask]
        match_init_proba = F.grid_sample(
            init_proba[None, None],
            match_sampler[None, None],
            mode="bilinear",
            align_corners=True,
        ).view(-1)
        sampled_init_proba = torch.cat([sampled_init_proba, match_init_proba], dim=0)
        # Expected distance to the nearest neighbour (eq. 4)
        scales = 1 / (torch.sqrt(sampled_init_proba))
        scales.clamp_(1, self.width / 10)
        # Scale by the distance to the camera centre
        scales.mul_(1 / self.f)
        scales *= torch.linalg.vector_norm(
            new_pts - keyframe.approx_centre[None], dim=-1
        )
        scales = torch.log(scales.clamp(1e-6, 1e6)).unsqueeze(-1).repeat(1, 3)

        ## Initialize opacities
        opacities = torch.ones(f_dc.shape[0], 1, device="cuda")
        # Lower inital opacity depending for innacurate points
        opacities[: sampled_uv.shape[0]] *= (
            0.07 * accurate_mask[..., None] + 0.02 * ~accurate_mask[..., None]
        )
        # High opacity for triangulated Gaussians
        opacities[sampled_uv.shape[0] :] *= 0.2
        opacities = inverse_sigmoid(opacities)

        ## Initialize SH, rotations as identity
        f_rest = torch.zeros(
            f_dc.shape[0],
            (self.max_sh_degree + 1) * (self.max_sh_degree + 1) - 1,
            3,
            device="cuda",
        )
        rots = torch.zeros(f_dc.shape[0], 4, device="cuda")
        rots[:, 0] = 1

        ## Get which Gaussians should be pruned
        if self.xyz.shape[0] > 0:
            # Only keep Gaussians with non neglectible opacity
            valid_gs_mask = self.opacity[:, 0] > 0.05

            # Discard huge Gaussians
            dist = torch.linalg.vector_norm(
                self.xyz - keyframe.approx_centre[None], dim=-1
            )
            screen_size = self.f * self.scaling.max(dim=-1)[0] / dist
            valid_gs_mask *= screen_size < 0.5 * self.width
        else:
            valid_gs_mask = torch.ones(0, device="cuda", dtype=torch.bool)
        gs_mask_2 = valid_gs_mask.clone()

        # for MEI
        raw_gaussians = {
            "xyz": new_pts,
            "f_dc": f_dc,
            "opacity": opacities,
            "scaling": scales,
        }
        gs_mask = merge_mask(gs_mask_1, gs_mask_2) if self.xyz.shape[0] > 0 else None
        self.pre_plan_training_trace(self.args.num_iterations)

        ## Append the new Gaussians
        extension_tensors = {
            "xyz": new_pts,
            "f_dc": f_dc,
            "f_rest": f_rest,
            "opacity": opacities,
            "scaling": scales,
            "rotation": rots,
        }
        with self.lock:
            self.optimizer.add_and_prune(extension_tensors, valid_gs_mask)

        return raw_gaussians, gs_mask
    
    def optimization_idx(self, iter_in_loop, finetuning=False, pick_type='random'):
        if finetuning:
            return np.random.choice(self.active_frames_gpu)
        if pick_type == 'random':
            if (
                np.random.rand() > self.use_last_frame_proba
                or self.last_trained_id == -1
                or finetuning
            ):
                keyframe_id = np.random.choice(self.active_frames_gpu)
            else:
                keyframe_id = -1
            return keyframe_id
        elif pick_type == 'slide-window':
            import random
            window_size = self.window_size
            num_kf = len(self.active_frames_gpu)
            if num_kf <= window_size:
                return self.optimization_idx(iter_in_loop, finetuning)
            else:
                if (
                    np.random.rand() > self.use_last_frame_proba
                    or self.last_trained_id == -1
                    or finetuning
                ):
                    keyframe_id = -random.randint(2, window_size + 1)
                else:
                    keyframe_id = -1
                return keyframe_id
        elif pick_type == 'follow_plan':
            return self.current_training_trace[iter_in_loop]
        else:
            raise NotImplementedError(f"Unknown pick_type: {pick_type}")

    def optimization_step_extra(self, iter_in_loop=0, finetuning=False):
        if finetuning:
            self.optimization_step_finetuning(iter_in_loop, finetuning=True)
            return
        
        window_size = self.window_size  # 10
        if len(self.keyframes) <= window_size:
            return

        keyframe_id = int(np.random.choice(
            list(range(
                max(0, len(self.keyframes) - self.max_active_keyframes),
                len(self.keyframes) - window_size
                ))
        ))
        keyframe = self.keyframes[keyframe_id]

        if keyframe_id not in self.fix_kf_id:
            self.fix_kf_id.append(keyframe_id)

        if keyframe.device.type == 'cpu':
            print(keyframe.device)
            keyframe.to('cuda')
            print(keyframe.device)

        lvl = keyframe.pyr_lvl
    
    # get tile mask & render mask
        tile_mask =  None
        render_mask = None

        # Zero gradients
        keyframe.zero_grad()
        self.optimizer.zero_grad()

        # Render image and depth
        render_pkg = self.render_from_id(
            keyframe_id, pyr_lvl=lvl, tile_mask=tile_mask, finetuning=finetuning
        )
        image = render_pkg["render"]
        invdepth = render_pkg["invdepth"]

        gt_image = keyframe.image_pyr[lvl]
        mono_idepth = keyframe.get_mono_idepth(lvl)

        # Mask image and depth if necessary
        if keyframe.mask_pyr is not None:
            image = image * keyframe.mask_pyr[lvl]
            gt_image = gt_image * keyframe.mask_pyr[lvl]
            invdepth = invdepth * keyframe.mask_pyr[lvl]
            mono_idepth = mono_idepth * keyframe.mask_pyr[lvl]
    
    # deal with render_mask
        if render_mask is not None and not self.use_fused_loss:
            gt_image = gt_image * render_mask
            mono_idepth = mono_idepth * render_mask

        # Loss
        if not self.use_fused_loss:
            torch.cuda.nvtx.range_push("GS -- loss compute")
            l1_loss = (image - gt_image).abs()
            ssim_loss = 1 - fused_ssim(image[None], gt_image[None])
            depth_loss = (invdepth - mono_idepth).abs().mean()
            loss = (
                self.lambda_dssim * ssim_loss
                + (1 - self.lambda_dssim) * l1_loss.mean()
                # + l1_loss.mean()
                + keyframe.depth_loss_weight * depth_loss
            )
            torch.cuda.nvtx.range_pop()
            loss.backward()
        else:
            tile_mask_for_loss = tile_mask if tile_mask is not None else torch.empty(0)
            loss_map = self.fused_loss(image[None], gt_image[None], invdepth, mono_idepth, tile_mask=tile_mask_for_loss, l1_ratio=(1 - self.lambda_dssim), depth_ratio=keyframe.depth_loss_weight)
            loss_map.backward(gradient=torch.ones_like(loss_map))
            l1_loss = loss_map.detach()  # fused loss return l1_loss for masking

        # Optimizers
        with torch.no_grad():
            # Pose optimization
            torch.cuda.nvtx.range_push("GS -- KF update")
            keyframe.step()
            torch.cuda.nvtx.range_pop()

            # Skip the scene optimization if the current keyframe is a test keyframe
            if not keyframe.info["is_test"]:
                # Scene Gaussian optimization
                torch.cuda.nvtx.range_push("GS -- Gaussians update")
                valid_grad_mask = render_pkg["visibility_filter"]
                self.optimizer.step(
                    valid_grad_mask, render_pkg["radii"].shape[0]
                )
                torch.cuda.nvtx.range_pop()
    
    def optimization_loop(self, n_iters: int, run_until_interupt: bool = False):
        SceneModel.optimization_loop(self, n_iters, run_until_interupt)

        # for valid gaussian
        if len(self.keyframes) > 0 and len(self.keyframes) % self.prune_interval == 0:
            self.prune_mask = self.optimizer.valid_gaussian_record > 0
            self.optimizer.add_and_prune(self.make_dummy_ext_tensor(), self.prune_mask)
            self.is_prune_mask_sent = False

    def extra_optimization_loop(self, n_extra_iters: int):
        gaussian_params_record = {}
        for k, param in self.gaussian_params.items():
            gaussian_params_record[k] = param['val'].detach().clone()

        self.fix_kf_id = []
        for _ in range(n_extra_iters):
            self.optimization_step_extra()

        # grad filter
        gaussian_delta = None
        if len(self.keyframes) > self.window_size:
            gaussian_delta = {}
            ignore_keys = ['f_dc', 'f_rest']
            for k in gaussian_params_record.keys():
                if k in ignore_keys:
                    self.optimizer.params[k]['val'] = gaussian_params_record[k]
                    continue
                delta = self.optimizer.params[k]['val'] - gaussian_params_record[k]
                delta_mag = delta.reshape([delta.shape[0], -1])
                delta_mag = torch.sum(torch.abs(delta_mag), dim=-1).flatten()
                threshold = torch.kthvalue(delta_mag, k=int((1 - self.args.history_fixing_ratio) * delta_mag.numel())).values
                mask = delta_mag > threshold
                mask_idx = mask2index(mask)
                masked_delta = delta[mask]

                with torch.no_grad():
                    gaussian_delta[k] = self.optimizer.params[k]['val'][mask].detach().clone().half()
                    gaussian_delta[k + '_index'] = mask_idx

                    updated_param = gaussian_params_record[k].clone()
                    updated_param[mask] += masked_delta
                    self.optimizer.params[k]['val'] = updated_param

        return gaussian_delta

    def pre_plan_training_trace(self, num_iter):
        self.current_training_trace = []
        for i in range(num_iter):
            train_id = self.optimization_idx(i, finetuning=False, pick_type=self.args.kf_pick_type)
            self.current_training_trace.append(int(train_id))
