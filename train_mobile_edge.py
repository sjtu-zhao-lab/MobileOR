import os
import time

import numpy as np
import torch
from tqdm import tqdm

from socketserver import TCPServer
from http.server import SimpleHTTPRequestHandler
from args import get_args
from threading import Thread
from dataloaders.image_dataset import ImageDataset
from dataloaders.stream_dataset import StreamDataset
from poses.feature_detector import Detector
from poses.matcher import Matcher
from poses.pose_initializer import PoseInitializer
from poses.triangulator import Triangulator
from scene.dense_extractor import DenseExtractor
from scene.keyframe import Keyframe
from scene.mono_depth import MonoDepthEstimator
from scene.scene_model import SceneModel
from gaussianviewer import GaussianViewer
from webviewer.webviewer import WebViewer
from graphdecoviewer.types import ViewerMode
from utils import align_mean_up_fwd, increment_runtime, hack_device_memory, resize_image

# MEI
import cv2
from queue import Queue
from threading import Thread
import threading
from scene.communication import (
    handshake_with_edge, handshake_with_mobile,
    MEMClient, MEEServer,
)
from scene.scene_model_mei import MEESceneModel, MEMSceneModel


def fake_video_stream(dataset, send_queue, receive_queue, local_queue, mobile_init_signal: threading.Semaphore, image_bytes_cache: dict):
    first_img, first_info = dataset.getnext()  # for initialization
    send_queue.put({
        'message_type': 'frame',
        'frame': first_img,
    })
    local_queue.put({
        'message_type': 'frame',
        'frame': first_img,
    })

    # wait for initialization
    while True:
        receive_param = receive_queue.get()
        if receive_param['message_type'] == 'info' and receive_param['info'] == 'start':
            mobile_init_signal.acquire()
            print("Both mobile and edge are initialized. Start to send frames.")
            break

    for i in range(0, len(dataset)):
        if i == 0:
            img, info = first_img, first_info
        else:
            img, info = dataset.getnext()
        send_frame = {
            'message_type': 'frame',
            'frame': img,
            'name': info['name'],
            'is_test': info['is_test']
        }
        if 'Rt' in info:
            send_frame['Rt'] = info['Rt']
        send_queue.put(send_frame)
        image_bytes_cache[info['name']] = img
        time.sleep(0.0333)
    send_queue.put({'message_type': 'info', 'info': 'end'})
    print("End of video stream")


def train_mobile(args):
    # for MEI
    is_connected = handshake_with_edge(host=args.edge_ip, port=args.edge_port, max_retries=10, retry_interval=3)
    if not is_connected:
        raise RuntimeError("Mobile cannot connect to Edge")
    
    # prepare inputs & client
    dataset = ImageDataset(args)
    send_queue = Queue(maxsize=1)
    receive_queue = Queue(maxsize=1000)
    local_queue = Queue(maxsize=1)
    mobile_init_signal = threading.Semaphore(0)
    image_bytes_cache = {}
    fake_video_thd = Thread(
        target=fake_video_stream, 
        args=(dataset, send_queue, receive_queue, local_queue, mobile_init_signal, image_bytes_cache)
    )
    client = MEMClient(
        client_ip=args.mobile_ip, client_port=args.mobile_port,
        server_ip=args.edge_ip, server_port=args.edge_port,
        send_queue=send_queue, receive_queue=receive_queue,
        do_zip=args.do_zip, display_comm_time=args.display_comm_time
    )
    fake_video_thd.start()
    client.start()

    # Initialize other modules
    gpu_device = torch.device('cuda:0')
    downsampling = args.downsampling
    long_edge_size = args.img_size
    crop_edge = args.crop_edge
    first_frame = local_queue.get()['frame']
    resized_frame, _ = resize_image(first_frame, downsampling, long_edge_size, crop_edge)
    width, height = resized_frame.shape[2], resized_frame.shape[1]
    scene_model = MEMSceneModel(width, height, args, receive_queue)
    scene_model.image_bytes_cache = image_bytes_cache
    mobile_init_signal.release()

    # TODO: add viewer

    print(f"Starting reconstruction")
    reconstruction_start_time = time.time()
    scene_model.run()
    reconstruction_time = time.time() - reconstruction_start_time

    # kf time record
    num_kf = len(scene_model.keyframes)
    avg_kf_time = reconstruction_time / num_kf
    print(f"  -- Number of keyframes: {num_kf}, total time: {reconstruction_time:.4f} s, average time: {avg_kf_time:.4f} s")

    # memory record
    print(f"  -- Memory usage: {torch.cuda.max_memory_allocated(gpu_device)/1024**3:.4f} GB")

    client.stop()

    # kf time record
    # TODO

    # Save the model and metrics
    if args.save_before_finetune:
        if not args.no_saving:
            print("Saving the reconstruction to:", args.model_path)
            metrics = scene_model.save(args.model_path, reconstruction_time)
        else:
            metrics = scene_model.save("", reconstruction_time)
        print(
            ", ".join(
                f"{metric}: {value:.3f}"
                if isinstance(value, float)
                else f"{metric}: {value}"
                for metric, value in metrics.items()
            )
        )

    if args.test_keyframes:
        save_path = None
        if args.save_keyframes:
            save_path = os.path.join(args.model_path, "test_images")
            os.makedirs(save_path, exist_ok=True)
        scene_model.test_keyframes(args.test_hold > 0, save_path=save_path)

    # Fine tuning after initial reconstruction
    print(f"Fine-tune with {args.save_at_finetune_epoch} epochs")
    if len(args.save_at_finetune_epoch) > 0:
        finetune_epochs = max(args.save_at_finetune_epoch)
        torch.cuda.empty_cache()
        scene_model.inference_mode = False
        pbar = tqdm(range(0, finetune_epochs), desc="Fine tuning")
        for epoch in pbar:
            # Run one epoch of fine-tuning
            epoch_start_time = time.time()
            scene_model.finetune_epoch()
            epoch_time = time.time() - epoch_start_time
            reconstruction_time += epoch_time
                
        # Set to inference mode so that the model can be rendered properly
        scene_model.inference_mode = True

    # Set to inference mode so that the model can be rendered properly
    scene_model.enable_inference_mode()

    if args.test_keyframes:
        save_path = None
        if args.save_keyframes:
            save_path = os.path.join(args.model_path, "test_images")
            os.makedirs(save_path, exist_ok=True)
        scene_model.test_keyframes(args.test_hold > 0, save_path=save_path)
    
    if args.test_preview:
        print(f"Average Preview PSNR: {scene_model.preview_psnr_sum / scene_model.preview_num}")

    # Save the model and metrics
    if not args.no_saving:
        print("Saving the reconstruction to:", args.model_path)
        metrics = scene_model.save(args.model_path, reconstruction_time)  # len(dataset))
    else:
        metrics = scene_model.save("", reconstruction_time)  # len(dataset))
    print(
        ", ".join(
            f"{metric}: {value:.3f}"
            if isinstance(value, float)
            else f"{metric}: {value}"
            for metric, value in metrics.items()
        )
    )

    # TODO: add viewer

def train_edge(args):
    # for MEI
    is_connected = handshake_with_mobile(host="0.0.0.0", port=args.edge_port)
    if not is_connected:
        raise RuntimeError("Edge cannot connect to Mobile")
    
    send_queue = Queue(maxsize=1000)
    receive_queue = Queue(maxsize=1000)
    server = MEEServer(
        server_ip=args.edge_ip, server_port=args.edge_port,
        send_queue=send_queue, receive_queue=receive_queue,
        do_zip=args.do_zip, display_comm_time=args.display_comm_time
    )
    server.start()

    # Initialize other modules
    print("Initializing modules and running just in time compilation, may take a while...")
    gpu_device = torch.device('cuda:0')
    downsampling = args.downsampling
    long_edge_size = args.img_size
    crop_edge = args.crop_edge
    first_frame = receive_queue.get()['frame']
    resized_frame, downsampling = resize_image(first_frame, downsampling, long_edge_size, crop_edge)
    width, height = resized_frame.shape[2], resized_frame.shape[1]
    max_error = max(args.match_max_error * width, 1.5)
    # min_displacement = max(args.min_displacement * width, 30)
    min_displacement = args.min_displacement * width
    matcher = Matcher(args.fundmat_samples, max_error)
    triangulator = Triangulator(
        args.num_kpts, args.num_prev_keyframes_miniba_incr, max_error
    )
    pose_initializer = PoseInitializer(
        width, height, triangulator, matcher, 2 * max_error, args
    )
    focal = pose_initializer.f_init
    dense_extractor = DenseExtractor(width, height)
    depth_estimator = MonoDepthEstimator(width, height)
    scene_model = MEESceneModel(width, height, args, send_queue, matcher)
    detector = Detector(args.num_kpts, width, height)

    # TODO: add viewer

    n_frames = 0
    n_keyframes = 0
    needs_reboot = False
    bootstrap_keyframe_dicts = []
    bootstrap_desc_kpts = []
    # Dict of runtimes for each step
    runtimes = ["Load", "BAB", "tri", "BAI", "Add", "Init", "Opt", "anc"]
    runtimes = {key: [0, 0] for key in runtimes}
    metrics = {}
    # kf time record
    kf_times = []
    # skip some kf testing
    rest = 0
    # pbar
    pbar = tqdm(range(0, 10000))  # use a big number to represent video stream

    send_queue.put({"message_type": 'info', "info": 'start'})

    ## Scene reconstruction
    print(f"Starting reconstruction")
    reconstruction_start_time = time.time()

# main loop   
    while True:
        # read message from mobile out
        input_param = receive_queue.get()
        if input_param['message_type'] == 'info' and input_param['info'] == 'end':
            break
        elif input_param['message_type'] == 'frame':
            image_bytes = input_param['frame']
            info = {'name': input_param['name'], 'is_test': input_param['is_test']}
            if 'Rt' in input_param:
                info['Rt'] = input_param['Rt']
            n_frames += 1
            pbar.update(1)
        else:
            continue

        image = resize_image(image_bytes, downsampling, long_edge_size, crop_edge)[0].cuda()

        # for frameID in pbar:
        start_time = time.time()

        # TODO: add viewer
        
        if n_keyframes == 0:
            # image, info = dataset.getnext()
            prev_desc_kpts = detector(image)
            bootstrap_keyframe_dicts = [{"image": image, "info": info}]
            bootstrap_desc_kpts = [prev_desc_kpts]
            n_keyframes += 1
            continue

        # kf time record
        torch.cuda.synchronize()
        kf_start_time = time.perf_counter()

        # image, info = dataset.getnext()

        # skip some kf testing
        if not info['is_test'] and rest > 0:
            rest -= 1
            continue

        desc_kpts = detector(image)
        # Match features between the previous and current frame
        curr_prev_matches = matcher(desc_kpts, prev_desc_kpts)
        # Determine if we should add a keyframe based on the matches
        dist = torch.norm(curr_prev_matches.kpts - curr_prev_matches.kpts_other, dim=-1)
        should_add_keyframe = (
            dist.median() > min_displacement
            and len(curr_prev_matches.kpts) > args.min_num_inliers
        )
        # Always add test frames so we estimate their poses
        # should_record_keyframe = should_add_keyframe
        should_add_keyframe |= info["is_test"]
        increment_runtime(runtimes["Load"], start_time)

        # skip some kf testing
        if not info['is_test']:
            rest = min_displacement // (max(1, min_displacement) * 3)

        if should_add_keyframe:
            ## Bootstrap
            # Accumulate keyframes for pose initialization
            if n_keyframes < args.num_keyframes_miniba_bootstrap:
                bootstrap_keyframe_dicts.append({"image": image, "info": info})
                bootstrap_desc_kpts.append(desc_kpts)

            if n_keyframes == args.num_keyframes_miniba_bootstrap - 1:
                start_time = time.time()
                Rts, f, _ = pose_initializer.initialize_bootstrap(bootstrap_desc_kpts)
                focal = f.cpu().item()
                increment_runtime(runtimes["BAB"], start_time)
                for index, (keyframe_dict, desc_kpts, Rt) in enumerate(
                    zip(bootstrap_keyframe_dicts, bootstrap_desc_kpts, Rts)
                ):
                    start_time = time.time()
                    if args.use_colmap_poses:
                        Rt = keyframe_dict["info"]["Rt"]
                        f = keyframe_dict["info"]["focal"]
                    keyframe = Keyframe(
                        keyframe_dict["image"],
                        keyframe_dict["info"],
                        desc_kpts,
                        Rt,
                        index,
                        f,
                        dense_extractor,
                        depth_estimator,
                        triangulator,
                        args,
                    )
                    scene_model.add_keyframe(keyframe, f)
                    increment_runtime(runtimes["Add"], start_time)
                # TODO: add viewer
                prev_keyframe = keyframe
                for index in range(args.num_keyframes_miniba_bootstrap):
                    start_time = time.time()
                    raw_gaussians, gs_mask = scene_model.add_new_gaussians(index)
                    scene_model.send_new_params(index, raw_gaussians, gs_mask)
                    increment_runtime(runtimes["Init"], start_time)
                start_time = time.time()
                scene_model.optimization_loop(args.num_iterations)
                gaussian_delta = None
                if args.num_extra_iterations > 0:
                    gaussian_delta = scene_model.extra_optimization_loop(args.num_extra_iterations)
                scene_model.send_history_params(gaussian_delta)
                increment_runtime(runtimes["Opt"], start_time)
                last_reboot = n_keyframes

            ## Reboot
            if (
                args.enable_reboot
                and scene_model.approx_cam_centres is not None
                and len(scene_model.anchors)
            ):
                # Check if the camera baseline is a lot smaller or larger than expected
                last_centers = scene_model.approx_cam_centres[-20:]
                rel_dist = torch.norm(
                    last_centers[1:] - last_centers[:-1], dim=-1
                ).mean()
                needs_reboot = (
                    rel_dist > 0.1 * 5 or rel_dist < 0.1 / 3
                ) and n_keyframes - last_reboot > 50
            if needs_reboot:
                # Reboot: run mini BA on the last 8 keyframes
                bs_kfs = scene_model.keyframes[-8:]
                bootstrap_desc_kpts = [bs_kf.desc_kpts for bs_kf in bs_kfs]
                in_Rts = torch.stack([kf.get_Rt() for kf in bs_kfs])
                Rts, _, final_residual = pose_initializer.initialize_bootstrap(
                    bootstrap_desc_kpts, rebooting=True
                )
                # Check if the reboot succeeded
                if final_residual < max_error * 0.5:
                    Rts = align_mean_up_fwd(Rts, in_Rts)
                    for Rt, keyframe in zip(Rts, bs_kfs):
                        keyframe.set_Rt(Rt)
                    # Reset the scene model and reinitialize the gaussians
                    scene_model.reset()
                    for i in range(3, 0, -1):
                        scene_model.add_new_gaussians(-i)
                    for _ in range(3 * args.num_iterations):
                        scene_model.optimization_step()
                    needs_reboot = False
                    last_reboot = n_keyframes

            ## Incremental reconstruction
            # Incremental pose initialization
            if n_keyframes >= args.num_keyframes_miniba_bootstrap:
                start_time = time.time()
                prev_keyframes = scene_model.get_prev_keyframes(
                    args.num_prev_keyframes_miniba_incr, True, desc_kpts
                )
                increment_runtime(runtimes["tri"], start_time)
                start_time = time.time()
                Rt = pose_initializer.initialize_incremental(
                    prev_keyframes, desc_kpts, n_keyframes, info["is_test"], image
                )
                increment_runtime(runtimes["BAI"], start_time)
                start_time = time.time()
                if Rt is not None:
                    if args.use_colmap_poses:
                        Rt = info["Rt"]
                        
                    # nvtx
                    torch.cuda.nvtx.range_push("ADD add keyframe")
                    keyframe = Keyframe(
                        image,
                        info,
                        desc_kpts,
                        Rt,
                        n_keyframes,
                        f,
                        dense_extractor,
                        depth_estimator,
                        triangulator,
                        args,
                    )
                    scene_model.add_keyframe(keyframe)
                    # nvtx
                    torch.cuda.nvtx.range_pop()

                    prev_keyframe = keyframe
                    increment_runtime(runtimes["Add"], start_time)
                    # Gaussian initialization
                    start_time = time.time()
                    raw_gaussians, gs_mask = scene_model.add_new_gaussians()
                    scene_model.send_new_params(len(scene_model.keyframes) - 1, raw_gaussians, gs_mask)
                    increment_runtime(runtimes["Init"], start_time)
                    start_time = time.time()
                    scene_model.optimization_loop(args.num_iterations)
                    gaussian_delta = None
                    if args.num_extra_iterations > 0:
                        gaussian_delta = scene_model.extra_optimization_loop(args.num_extra_iterations)
                    scene_model.send_history_params(gaussian_delta)
                    increment_runtime(runtimes["Opt"], start_time)
                else:
                    should_add_keyframe = False
        
        # kf time record
        torch.cuda.synchronize()
        kf_end_time = time.perf_counter()
        if should_add_keyframe and not info['is_test']:
            kf_times.append(kf_end_time - kf_start_time)

        if should_add_keyframe:
            ## Check if anchor creation is needed based on the primitives' size 
            start_time = time.time()
            # for stable reconstruction
            # scene_model.place_anchor_if_needed()  # TODO: support achor
            increment_runtime(runtimes["anc"], start_time)

            n_keyframes += 1
            if not info["is_test"]:
                prev_desc_kpts = desc_kpts

            ## Intermediate evaluation
            if (
                n_keyframes % args.test_frequency == 0
                and args.test_frequency > 0
                and (args.test_hold > 0 or args.eval_poses)
            ):
                # metrics = scene_model.evaluate(args.eval_poses)
                metrics = scene_model.evaluate(args.eval_poses, all=True)
            
            ## test preview
            if args.test_preview:
                scene_model.test_preview(save_path=None)  # os.path.join(args.model_path, "preview"))

            ## Display optimization progress and metrics
            bar_postfix = []
            for key, value in metrics.items():
                bar_postfix += [f"\033[31m{key}:{value:.2f}\033[0m"]
            if args.display_runtimes:
                time_record = f"$$ TIME RECORD @KeyFrame{n_keyframes}: "
                for key, value in runtimes.items():
                    if value[1] > 0:
                        time_record += f"{key}:{1000 * value[0] / value[1]:.1f},{value[0]},{value[1]} | "
                print(time_record)
            if args.display_memory:
                hack_device_memory()
            bar_postfix += [
                f"\033[36mFocal:{focal:.1f}",
                f"\033[36mKeyframes:{n_keyframes}\033[0m",
                f"\033[36mGaussians:{scene_model.n_active_gaussians}\033[0m",
                f"\033[36mAnchors:{len(scene_model.anchors)}\033[0m",
            ]
            pbar.set_postfix_str(",".join(bar_postfix), refresh=False)

    reconstruction_time = time.time() - reconstruction_start_time

    pbar.close()

    send_queue.put({"message_type": 'info', "info": 'end'})
    server.stop()

    # kf time record
    num_kf = len(kf_times)
    avg_kf_time = np.average(kf_times)
    print(f"  -- Number of keyframes: {num_kf}, total time: {np.sum(kf_times):.4f} s, average time: {avg_kf_time:.4f} s")

    # memory record
    print(f"  -- Memory usage: {torch.cuda.max_memory_allocated(gpu_device)/1024**3:.4f} GB")

    # Save the model and metrics
    if args.save_before_finetune:
        if not args.no_saving:
            print("Saving the reconstruction to:", args.model_path)
            metrics = scene_model.save(args.model_path, reconstruction_time, n_frames)
        else:
            metrics = scene_model.save("", reconstruction_time, n_frames)
        print(
            ", ".join(
                f"{metric}: {value:.3f}"
                if isinstance(value, float)
                else f"{metric}: {value}"
                for metric, value in metrics.items()
            )
        )

    # Fine tuning after initial reconstruction
    print(f"Fine-tune with {args.save_at_finetune_epoch} epochs")
    if len(args.save_at_finetune_epoch) > 0:
        finetune_epochs = max(args.save_at_finetune_epoch)
        torch.cuda.empty_cache()
        scene_model.inference_mode = False
        pbar = tqdm(range(0, finetune_epochs), desc="Fine tuning")
        for epoch in pbar:
            # Run one epoch of fine-tuning
            epoch_start_time = time.time()
            scene_model.finetune_epoch()
            epoch_time = time.time() - epoch_start_time
            reconstruction_time += epoch_time
                
        # Set to inference mode so that the model can be rendered properly
        scene_model.inference_mode = True

    # Set to inference mode so that the model can be rendered properly
    scene_model.enable_inference_mode()

    if args.test_keyframes:
        save_path = None
        if args.save_keyframes:
            save_path = os.path.join(args.model_path, "test_images")
            os.makedirs(save_path, exist_ok=True)
        scene_model.test_keyframes(args.test_hold > 0, save_path=save_path)
    
    if args.test_preview:
        print(f"Average Preview PSNR: {scene_model.preview_psnr_sum / scene_model.preview_num}")

    # Save the model and metrics
    if not args.no_saving:
        print("Saving the reconstruction to:", args.model_path)
        metrics = scene_model.save(args.model_path, reconstruction_time, n_frames)  # len(dataset))
    else:
        metrics = scene_model.save("", reconstruction_time, n_frames)  # len(dataset))
    print(
        ", ".join(
            f"{metric}: {value:.3f}"
            if isinstance(value, float)
            else f"{metric}: {value}"
            for metric, value in metrics.items()
        )
    )

    # TODO: add viewer


if __name__ == '__main__':
    torch.random.manual_seed(0)
    torch.cuda.manual_seed(0)
    np.random.seed(0)

    args = get_args()

    assert args.mei_mode == 'mobile_edge', 'Only mobile_edge mode is supported in train_mobile_edge.py'

    if args.mei_role == 'edge':
        train_edge(args)
    elif args.mei_role == 'mobile':
        train_mobile(args)
    else:
        raise ValueError('MEI role must be either "edge" or "mobile"')