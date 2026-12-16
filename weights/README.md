# Checkpoints and setup

Use the repository root as the working directory. Download the files directly into `weights/`. Only load trusted checkpoints. Verify SHA-256 before running inference. Model binaries are excluded from Git.

| Dataset / use | File and source | SHA-256 |
|---|---|---|
| UAVDT vehicles | [weights.pt](https://github.com/leimingsiji/SR-ILM/releases/download/v1.0.0/weights.pt) · ten-class VisDrone detector trained by the authors. | `b1ad41282047aadf77b790b39b86123242c6a86bf2a57c1432dd67936952ab09` |
| VisDrone five-class evaluation | [yolo11m.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt) · COCO, 80 classes | `d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95` |
| Optional appearance on both datasets | [mot17_sbs_S50.pth](https://drive.google.com/file/d/1rUYqWIj0nsQ23rDSv8NVx0Rrp3Lco1KP/view?usp=drive_link) · full MOT17 SBS-S50 | `eb2e83afe774c85f20b735a7fabc423659c022387187eba449419c18dd6b4fa9` |

The COCO asset comes from [Ultralytics assets v8.3.0](https://github.com/ultralytics/assets/commit/0f20d143ac8f9e01322f85dcb5c10dc9b7ca1153), commit `0f20d143ac8f9e01322f85dcb5c10dc9b7ca1153`. Both detectors use [Ultralytics 8.4.71](https://github.com/ultralytics/ultralytics/commit/833aca9c0821aa10aa337a6c780997a201360799), commit `833aca9c0821aa10aa337a6c780997a201360799`.

## UAVDT accuracy

Use one visible GPU for the parent and child processes. The paper's full-split detections used FP32, image size 1536 and batches of four except for M0701. That sequence used batches of 16 and a separate PyTorch 1.13.1 / CUDA 11.7 detector environment. Tracking and scoring stay in the main environment. All live timing uses the main environment with batch 1.

```bash
python3.10 -m venv .venv-m0701
export SRILM_DENSE_PYTHON="$PWD/.venv-m0701/bin/python"
"$SRILM_DENSE_PYTHON" -m pip install torch==1.13.1 torchvision==0.14.1 nvidia-cuda-runtime-cu11==11.7.99 nvidia-cudnn-cu11==8.5.0.96 nvidia-cublas-cu11==11.10.3.66 nvidia-cuda-nvrtc-cu11==11.7.99 numpy==1.26.4 scipy==1.15.3 opencv-python==4.11.0.86 ultralytics==8.4.71 ultralytics-thop==2.1.6 Pillow==12.3.0 PyYAML==6.0.3 matplotlib==3.10.9
python3 verify_release.py --require-weights
```

Keep the main environment active. Export `SRILM_DENSE_PYTHON` in each new shell. For native UAVDT annotations, supply both `<sequence>_gt_whole.txt` and `<sequence>_gt_ignore.txt` in the GT folder. Avoid mixing converted annotations with the native split.

## Optional appearance encoder

Use the [TrackTrack model zoo](https://github.com/kamkyu94/TrackTrack/blob/ee7f1c5fcbdcac48ed8bfab38d52c0006bf304da/2.%20FastReID/README.md) full MOT17 checkpoint and configuration from the same revision. Keep the following arrays in the shell that runs the commands in the root README.

```bash
git clone https://github.com/kamkyu94/TrackTrack.git ../TrackTrack
git -C ../TrackTrack checkout ee7f1c5fcbdcac48ed8bfab38d52c0006bf304da
export PYTHONPATH="$(cd '../TrackTrack/2. FastReID' && pwd)"
appearance=(--reid-weights weights/mot17_sbs_S50.pth --reid-config "$PYTHONPATH/configs/MOT17/sbs_S50.yml")
reid=(--with-reid "${appearance[@]}")
python3 verify_release.py --require-weights --with-reid
```

The encoder uses the feature vector before the training classifier. A warning about the unused `heads.weight` classification matrix (487 × 2048 versus 0 × 2048) is expected. Investigate any other missing tensors. For motion-only evaluation omit this block and leave the arrays unset.
