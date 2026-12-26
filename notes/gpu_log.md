# GPU log

## 2026-12-25 - RunPod, RTX A5000
- Pod: RTX A5000 24 GB, $0.27/hr plus disk. Template PyTorch 2.8.0 / CUDA 13.2.0, 50 GB container disk. Driver 595.112.07, torch 2.15.0+cu132.
- Setup took 12 min: uv sync under 1 min, CIFAR-10-C download 11 min 28 s (4.1 MB/s from Zenodo).
- conv32, 10 epochs: 48 s per run, about 85 s with --augment (the crop is a Python loop on the CPU). evaluate.py: 33 s per checkpoint.
- Pod on for about 50 min (12:08 to 12:57), about $0.23 (50 min x $0.277/hr, not checked on the billing page).
- Next time: download the data again on a new pod. It takes under 15 min.

## 2026-12-25 - RunPod, RTX A5000
- Pod: RTX A5000 24 GB, $0.27/hr plus disk. Template PyTorch 2.8.0 / CUDA 13.2.0, 50 GB container disk. Driver 595.112.07, torch 2.15.0+cu132.
- Setup took 24 min: due to Toronto serever (server was extremly slow)
- resnet_18, 30 epochs: 16 mins per run, about 30 s per epoch
- nvidia-smi: GPU-Util 19–30%, 120–130W / 230W, 799 MiB / 23028 MiB
- Pod on for about 60 min about $0.27
