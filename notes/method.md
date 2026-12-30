# How to rerun

Get CIFAR-10-C from [Zenodo](https://zenodo.org/records/2535967) and unpack it to `data/CIFAR-10-C/`. CIFAR-10 downloads by itself.

```bash
uv run pytest
bash scripts/sweep.sh conv 32
uv run python scripts/train_ladder.py --arch conv --width 32 --lr 0.1 --final
uv run python scripts/run_airbench.py --seeds 0 1 2   # needs a CUDA GPU
uv run python scripts/evaluate.py checkpoints/<run_id>.pt
uv run python scripts/plot_probit.py --fit-arch conv resnet18 --name conv_family
uv run python scripts/plot_question1.py
```

The ResNet-18 command is in `scripts/pod_resnet18_seeds.sh`.

## Notes

- Learning rates for logreg, the MLPs and conv32 were picked on 5,000 held-out training images. ResNet-18 uses a common recipe, airbench94 its author's settings.
- Runs from uncommitted code end in `-dirty` and are not used.
- Two early predictions were not committed first. The data check on Dec 14 went in together with its result, and the MLP widths on Dec 15 had no hypothesis.
- In `figures/gap_by_corruption.png` each dot is the mean over 5 severities, with a 95% interval. The plan only had the four kinds, not the 15 single corruptions.
- Three lines of `third_party/airbench94.py` are changed: the data folder (two lines) and the return value.
