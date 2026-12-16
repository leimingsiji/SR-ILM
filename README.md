# SR-ILM · Online aerial multi-object tracking

**Environment** · Linux x86-64, Bash and one visible NVIDIA GPU. Use Python 3.10, PyTorch 2.1.2 with CUDA 12.1 and OpenCV 4.11.0. Run from this directory.

```bash
python3.10 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 YOLO_AUTOINSTALL=false
```

**Inputs** · Follow [weights and setup](weights/README.md) once for the detector checkpoints and optional ReID. Place [UAVDT](https://sites.google.com/view/grli-uavdt/) under `datasets/UAVDT/{UAV-benchmark-M,UAV-benchmark-MOTD_v1.0/GT}` and [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) under `datasets/VisDrone2019-MOT-test-dev/{sequences,annotations}`. Use the native annotations including ignore regions. The [sequence list](configs/sequence_membership.json) covers all six study groups. The evaluation commands select only the two main benchmarks.

**Accuracy** · The two commands evaluate SR-ILM and Core on all 20 UAVDT and 17 VisDrone videos. Both datasets use the same inference pipeline with batches of four images. With the optional Bash array from the setup guide they also report +ReID. Use fresh output folders. Compare each `metrics.csv` with [Tables 2 and 3](results/main_benchmarks.csv). The paper reports +ReID separately in Table 4. Cross-platform differences around ±0.01–0.05 points are possible. Discrete assignments can change more.

```bash
uav=(--dataset UAVDT --data-root datasets/UAVDT --weights weights/weights.pt)
vis=(--dataset VisDrone --data-root datasets/VisDrone2019-MOT-test-dev --weights weights/yolo11m.pt)
python src/run_eval.py "${uav[@]}" "${reid[@]}" --output runs/uav
python src/run_eval.py "${vis[@]}" "${reid[@]}" --output runs/vis
```

**Timing** · The paper measured FPS, P50/P95 and peak tensor memory on an NVIDIA A40, four physical CPU cores, FP32 and batch 1. SR-ILM reached 29.69 FPS on UAVDT, 9.56 on VisDrone and 25.78 on M0701. Test the observed Core > SR-ILM > SR-ILM + ReID trend locally. Hardware and load can change the values and ordering. Timing restores four OpenCV threads after imports and releases expired encoders between videos. Use `--all-methods "${appearance[@]}"` with ReID, or omit both arguments for SR-ILM alone.

```bash
python src/run_timing.py "${uav[@]}" --all-methods "${appearance[@]}" --output runs/uav-time
python src/run_timing.py "${vis[@]}" --all-methods "${appearance[@]}" --output runs/vis-time
python src/run_timing.py "${uav[@]}" --sequence M0701 --output runs/dense
python3 verify_release.py
```

**Baseline sources** · [OATrack](https://doi.org/10.3390/s26165222) · [ByteTrack](https://github.com/FoundationVision/ByteTrack) · [Hybrid-SORT](https://github.com/ymzis69/HybridSORT) · [OC-SORT](https://github.com/noahcao/OC_SORT) · [BoostTrack++](https://github.com/vukasin-stanojevic/BoostTrack) · [ARC-SORT](https://github.com/Athlitix/arcsort). Baselines and the unpruned reference are reported as numbers only. See [licenses and notices](THIRD_PARTY_NOTICES.md).
