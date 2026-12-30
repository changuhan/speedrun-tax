# speedrun-tax

[airbench94](https://github.com/KellerJordan/cifar10-airbench) trains a CIFAR-10 model to 94% test accuracy in a few seconds on one GPU. This project asks whether its speed tricks cost something that clean accuracy does not show: robustness to corrupted images (CIFAR-10-C), compared with standard training at the same clean accuracy. CIFAR-10-C is the only robustness test so far. CIFAR-10.1 and calibration may come later.

## Method

1. Train a ladder of standard models: logistic regression → MLP → CNN → ResNet-18.
2. For each shift (corruption × severity), fit a line through the standard conv nets (conv32 and ResNet-18) in probit space: shifted accuracy against clean accuracy ("accuracy on the line", Miller et al. 2021).
3. Effective robustness (ER) = a model's shifted accuracy minus what the line predicts from its clean accuracy.
4. Measure airbench94's ER over 10 seeds. Then train the same network with all five training tricks off, and with only whitening off, to see whether the tricks cause the gap. The hypotheses and the decision rules were fixed before any airbench94 model was scored on CIFAR-10-C: [notes/preregistration.md](notes/preregistration.md).

## Status, 29 December 2026

| Model | Seeds | Clean accuracy | CIFAR-10-C, mean of 75 slices |
|---|---|---|---|
| conv32 | 3 | 68.5% | 59.0% |
| conv32, crop and flip | 3 | 67.5% | 56.2% |
| ResNet-18, 30 epochs | 3 | 93.6% | 71.3% |
| airbench94 | 10 | 93.2% | not scored yet |

- The 75 slices are the 15 benchmark corruptions at 5 severities. The line is fitted on the 9 standard runs in the table: `results/line_conv_family.csv`.
- airbench94 matches its paper over 10 seeds: 93.23% without test-time augmentation (paper: 93.25%) and 93.98% with it (paper: 94.01%).
- First out-of-sample test: a line fit on logreg + 3 MLPs predicts conv32 under light fog, but not under Gaussian noise, where conv32 falls up to 13.8 points below it. So the line for airbench94 has to be fit on conv-family models. Details in `notes/predictions.md`.
- Next: 7 more ResNet-18 seeds, the line on 16 runs, then airbench94 on CIFAR-10-C.

![conv32 against the line fit on logreg and MLPs](figures/probit_4models_test-conv.png)

## Layout

```
src/speedrun_tax/   data, models, train.py, eval (CIFAR-10-C), analysis (probit line, ER)
scripts/            train_ladder.py, evaluate.py, run_airbench.py, pod_resnet18_seeds.sh, plot_probit.py, sweep.sh
tests/              pytest
results/            results.csv (one row per run and eval set), sweep logs, line fits, ER
figures/            plots
notes/              preregistration.md, predictions.md (hypotheses and verdicts), lr_sweep.md, gpu_log.md
```

In `src/speedrun_tax/`, `third_party/airbench94.py` and the network in `models/airbench.py` are Keller Jordan's code (MIT license). Three lines of the first file are changed: the data folder (two lines) and the return value.

## Run

CIFAR-10 downloads on first use. Get CIFAR-10-C from [Zenodo](https://zenodo.org/records/2535967) and unpack it to `data/CIFAR-10-C/`.

```bash
uv sync
uv run pytest
bash scripts/sweep.sh conv 32
uv run python scripts/train_ladder.py --arch conv --width 32 --lr 0.1 --final
uv run python scripts/evaluate.py checkpoints/<run_id>.pt
uv run python scripts/plot_probit.py --fit-arch conv resnet18 --name conv_family
uv run python scripts/run_airbench.py --seeds 0 1 2
```

`sweep.sh` tries five learning rates on the validation split. `--final` saves a checkpoint and scores it on the clean test set, fog and gaussian_noise. `evaluate.py` adds the other 17 corruptions. `plot_probit.py` then fits the line on the conv nets. `run_airbench.py` needs a CUDA GPU. `pod_resnet18_seeds.sh` trains and scores ResNet-18 seeds 3-9 on a GPU pod, with the recipe of seeds 0-2.

The figure above is from 17 December, with one conv32 run. `uv run python scripts/plot_probit.py --fit-arch logreg mlp --test-arch conv` draws it again with all six.

## Rules

- The learning rates of logreg, the MLPs and conv32 were picked on a validation split (5,000 images held out from train), never on test or corrupted data. ResNet-18 uses a common CIFAR-10 recipe without a sweep, and airbench94 uses its author's settings.
- The standard models train on 45,000 images, because 5,000 are held out. airbench94 trains on all 50,000.
- Each hypothesis is committed in `notes/predictions.md` or `notes/preregistration.md` before the run that tests it. Two early entries broke this rule: the data check of 14 December was committed together with its result, and the MLP widths of 15 December had no hypothesis.
- Runs from uncommitted code are tagged `-dirty` and left out of the analysis.

## References

- Miller et al. 2021. [Accuracy on the Line](https://arxiv.org/abs/2107.04649)
- Taori et al. 2020. [Measuring Robustness to Natural Distribution Shifts in Image Classification](https://arxiv.org/abs/2007.00644)
- Hendrycks & Dietterich 2019. [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://arxiv.org/abs/1903.12261) (CIFAR-10-C)
- Recht et al. 2018. [Do CIFAR-10 Classifiers Generalize to CIFAR-10?](https://arxiv.org/abs/1806.00451) (CIFAR-10.1)
- Jordan 2024. [94% on CIFAR-10 in 3.29 Seconds on a Single GPU](https://arxiv.org/abs/2404.00498) (airbench)
