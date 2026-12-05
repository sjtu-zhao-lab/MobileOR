# MobileOR

MobileOR: Efficient Online 3D Reconstruction on Mobile Devices with Plug-in Server Collaboration (AAAI'27)

## Setup
### Server

Test on server(Ubuntu 22.04 + NVIDIA RTX 4090) with CUDA 12.8.

Create the environment:
```bash
cd MobileOR
conda create -n mobileor python=3.12 -y
conda activate mobileor
pip install torch torchvision xformers --index-url https://download.pytorch.org/whl/cu128
pip install cupy-cuda12x==13.6.0
pip install --no-build-isolation -r requirements.txt
```

### Mobile Device

Test on Orin NX with Jetpack 6.2.

Please create an environment with python 3.10 and refer to the [torch for Jetson](https://pypi.jetson-ai-lab.io/jp6/cu126) to install the correct version of torch. The other setup is the same as the server.

## Usage

Please refer the [data guidelines](https://github.com/graphdeco-inria/on-the-fly-nvs#data-guidelines) to prepare the data.

### Mobile/Server-only Mode
```bash
# MobileOR
python ./train.py -s ${SOURCE_PATH} --kf_pick_type slide-window --num_iterations 15 --use_fast_backend --use_last_frame_proba 0.6 --use_tile_mask --save_at_finetune_epoch 15
# On-the-fly-NVS (baseline)
python ./train.py -s ${SOURCE_PATH}
```

### Mobile-server Collaboration Mode
```bash
# Mobile-end
python ./train_mobile_edge.py -s ${SOURCE_PATH} --mei_mode mobile_edge --mei_role mobile --mobile_port ${MOBILE_PORT} --edge_ip ${SERVER_IP} --edge_port ${SERVER_PORT} --kf_pick_type slide-window --num_iterations 15 --use_fast_backend --use_last_frame_proba 0.6 --use_tile_mask --save_at_finetune_epoch 15
# Server
python ./train_mobile_edge.py --mei_mode mobile_edge --mei_role edge --mobile_port ${MOBILE_PORT} --edge_port ${SERVER_PORT} --kf_pick_type slide-window --num_iterations 15 --use_fast_backend --use_last_frame_proba 0.6 --use_tile_mask
```

### Key Arguments

| **Argument** | **Default** | **Description** |
| --- | --- | --- |
| `-s`, `--source_path` | `./data` | Input scene directory. In collaborative mode, set this on the mobile device. |
| `--mei_mode` | `mobile_only` | Reconstruction mode. Use `mobile_only` for standalone runs, `mobile_edge` for mobile–server collaboration, or `edge_only` to run reconstruction on the server. |
| `--mei_role` | `none` | Role of the current process. In collaborative mode, use `mobile` on the device and `edge` on the server. |
| `--num_iterations` | `30` | Online optimization iterations per keyframe. The MobileOR example uses `15`. |
| `--kf_pick_type` | `random` | Keyframe sampling strategy for online optimization. The MobileOR example uses `slide-window` to sample recent keyframes. |
| `--use_last_frame_proba` | `0.2` | Probability of explicitly selecting the latest keyframe during sampling. The MobileOR example uses `0.6`. |
| `--use_fast_backend` | off | Enable accelerated Gaussian Splatting. |
| `--use_tile_mask` | off | Enable tile masking to focus optimization on image regions with high reconstruction loss. |
| `--save_at_finetune_epoch` | `[]` | Fine-tune after online reconstruction for the largest number of epochs specified. The MobileOR example uses `15`. An empty list skips fine-tuning. |

### Other Functions and Use Cases

Please refer to the [On-the-fly-NVS](https://github.com/graphdeco-inria/on-the-fly-nvs) for more details.

## Acknowledgements

MobileOR is built upon the following projects:

- [On-the-fly-NVS](https://github.com/graphdeco-inria/on-the-fly-nvs)
- [3DGS](https://github.com/graphdeco-inria/gaussian-splatting)
- [Taming-GS](https://github.com/humansensinglab/taming-3dgs)

We thank the developers of these projects for their excellent work.