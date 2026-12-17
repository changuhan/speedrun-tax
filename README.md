# speedrun-tax

[airbench94](https://github.com/KellerJordan/cifar10-airbench) trains a CIFAR-10 model to 94% test accuracy in a few seconds on one GPU. This project asks whether its speed tricks cost something that clean accuracy does not show: robustness (CIFAR-10-C, CIFAR-10.1), calibration (ECE, NLL, Brier) or seed-to-seed stability, compared with standard training at the same clean accuracy.

## Method

1. Train a ladder of standard models: logistic regression → MLP → CNN → ResNet-18.
2. For each shift (corruption × severity), fit a line through the standard models in probit space: shifted accuracy against clean accuracy ("accuracy on the line", Miller et al. 2021).
3. Effective robustness (ER) = a model's shifted accuracy minus what the line predicts from its clean accuracy.
4. Measure airbench94's ER, then turn its tricks off one at a time to see which ones move it. Calibration and seed spread are compared against standard models at the same clean accuracy.

## Status, December 2026

- Models so far: logreg (40.5% clean), MLP width 64/256/1024 (49.6–52.3%), conv32 (68.7%).
- CIFAR-10-C so far: fog and gaussian_noise, severities 1–5.
- First out-of-sample test: a line fit on logreg + 3 MLPs predicts conv32 under light fog, but not under Gaussian noise, where conv32 falls up to 13.8 points below it. So the line for airbench94 has to be fit on conv-family models. Details in `notes/predictions.md`.
- Next: all 19 corruptions, calibration, more CNNs and ResNet-18, airbench94 over 10 seeds, then the ablations.

![conv32 against the line fit on logreg and MLPs](figures/probit_4models_test-conv.png)

## Layout

```
src/speedrun_tax/   data, models, train.py, eval (CIFAR-10-C), analysis (probit line, ER)
scripts/            train_ladder.py, sweep.sh, plot_probit.py
tests/              pytest
results/            results.csv (one row per run and eval set), sweep logs, line fits, ER
figures/            plots
notes/              predictions.md (hypotheses, committed before the run), lr_sweep.md
```

## Run

CIFAR-10 downloads on first use. Get CIFAR-10-C from [Zenodo](https://zenodo.org/records/2535967) and unpack it to `data/CIFAR-10-C/`.

```bash
uv sync
uv run pytest
bash scripts/sweep.sh conv 32
uv run python scripts/train_ladder.py --arch conv --width 32 --lr 0.1 --final
uv run python scripts/plot_probit.py --test-arch conv
```

`sweep.sh` tries five learning rates on the validation split. `--final` evaluates on the test set and CIFAR-10-C and adds rows to `results/results.csv`. `--test-arch conv` fits the line without conv and prints conv's ER.

## Rules

- The learning rate is picked on a validation split (5,000 images held out from train), never on test or corrupted data.
- Each hypothesis is committed in `notes/predictions.md` before the run that tests it.
- Runs from uncommitted code are tagged `-dirty` and left out of the analysis.

## References

- Miller et al. 2021. [Accuracy on the Line](https://arxiv.org/abs/2107.04649)
- Taori et al. 2020. [Measuring Robustness to Natural Distribution Shifts in Image Classification](https://arxiv.org/abs/2007.00644)
- Hendrycks & Dietterich 2019. [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://arxiv.org/abs/1903.12261) (CIFAR-10-C)
- Recht et al. 2018. [Do CIFAR-10 Classifiers Generalize to CIFAR-10?](https://arxiv.org/abs/1806.00451) (CIFAR-10.1)
- Jordan 2024. [94% on CIFAR-10 in 3.29 Seconds on a Single GPU](https://arxiv.org/abs/2404.00498) (airbench)
