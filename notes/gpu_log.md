# GPU log

Every session so far: RunPod, RTX A5000 24 GB, template PyTorch 2.8.0 / CUDA 13.2.0, 50 GB container disk, torch 2.15.0+cu132.

| Date | Setup | What ran | Time | GPU-Util | Pod on | Cost |
|---|---|---|---|---|---|---|
| 12/25 | 12 min | conv32, 10 epochs, 6 runs | 48 s per run, 85 s with --augment | not measured | 50 min | about $0.23 |
| 12/26 | 24 min | ResNet-18, 30 epochs, 3 seeds | 16 min per run, 30 s per epoch | 19–30% | 87 min | $0.403 |
| 12/28 | at most 4 min | airbench94, 9.9 epochs, 10 seeds | 96.8 s in total: 8.8 s per run, 14.3 s and 12.0 s for seeds 0 and 1 (GPU warm-up) | 0% in one reading, at 205 of 230 W | 21 min | $0.097 |

Notes
- 12/25: the crop is a Python loop on the CPU. evaluate.py takes 33 s per checkpoint.
- 12/26: setup was slow because the CIFAR-10 download from the Toronto server was slow. GPU memory was 0.8 of 23 GB. The GPU waits on the CPU most of the time.
- Next time: download the data again on a new pod. It takes under 15 min on a normal day.


