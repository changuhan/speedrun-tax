# speedrun-tax

[airbench94](https://github.com/KellerJordan/cifar10-airbench) trains a CIFAR-10 model to 94% test accuracy in a few seconds on one GPU. This project asks whether that speed has a hidden cost: is the fast model worse on corrupted images (CIFAR-10-C) than a standard model with the same clean accuracy?

**Answer so far: yes, and the cost is in noise.** At the same clean accuracy, airbench94 is 4.1 percentage points less accurate than ResNet-18 on the 15 corruptions together (95% interval 3.6 to 4.7, 10 seeds each). On noise alone it is 25 points less accurate. On blur and weather it is 1 to 2 points more accurate. Whether the speed tricks cause this is still open: that is question 2.

<img src="figures/noise_example.png" width="760" alt="A photo of a ship, clean and with two kinds of weak noise. Both models reach 93% on clean images. With noise, airbench94 falls to 48% and 43%, ResNet-18 only to 76% and 82%.">

One test image, clean and with the weakest noise in CIFAR-10-C. The bars show the accuracy on all 10,000 test images.

## Question 1: is there a robustness tax? (30 December 2026)

| Test images | airbench94 | ResNet-18 | Gap at the same clean accuracy | 95% interval |
|---|---|---|---|---|
| clean | 93.2% | 93.5% | | |
| all 15 corruptions | 67.1% | 71.5% | **-4.1 points** | -4.7 to -3.6 |
| noise | 27.7% | 52.7% | -25.1 points | -27.2 to -22.9 |
| blur | 71.1% | 69.2% | +2.0 points | +1.0 to +3.0 |
| weather | 83.8% | 82.9% | +1.2 points | +0.8 to +1.6 |
| digital | 76.1% | 76.4% | +0.0 points | -0.3 to +0.3 |

- **Verdict: tax.** The rule was fixed before any airbench94 model was scored on CIFAR-10-C: it is a tax if the whole 95% interval is below 0. The plan is in [notes/preregistration.md](notes/preregistration.md) and is registered on [OSF](https://osf.io/fpn9j).
- The plan predicted a gap of about 2 points. The measured gap is about twice as large.
- The whole gap comes from noise. Outside noise, the only large loss is contrast (9 points), and gains on the other digital corruptions make up for it.
- All scores are without test-time augmentation. airbench94 reaches 93.23% clean accuracy without it (paper: 93.25%) and 93.98% with it (paper: 94.01%).

<img src="figures/gap_by_corruption.png" width="760" alt="The gap for each of the 15 corruptions. The three kinds of noise are 23 to 29 points below zero and contrast is 9 points below zero. The others are between 3 points below and 6 points above zero.">

Each dot is one corruption, averaged over its 5 severities. The bars around the dots are 95% intervals. The split into four kinds was planned. The split into 15 single corruptions was not.

## What this does not show yet

- **The cause.** airbench94 and ResNet-18 are different networks, so the gap can come from the network or from the training tricks (whitening, identity init, scalebias, Lookahead and alternating flip). Question 2 tests this: train the same network with all five tricks off, and with only whitening off.
- **That whitening is to blame.** It is the first suspect, because it makes small differences between neighboring pixels larger, and noise is full of such differences. This is a guess until question 2 is answered.
- **Other standard networks.** ResNet-18 is the only one near 93% so far. With another network the gap can be smaller or larger. VGG-16 is planned.
- **Other shifts.** CIFAR-10-C is the only robustness test so far. CIFAR-10.1 and calibration may come later.

## Method

1. Train standard conv nets: 6 runs of a small network (conv32, 66-69% clean accuracy) and 10 runs of ResNet-18 (93.5%).
2. One corruption at one severity is a slice. There are 75 slices: 15 corruptions x 5 severities. For each slice, fit a line through the 16 runs: accuracy on the slice against clean accuracy, both in probit units ("accuracy on the line", Miller et al. 2021). The lines are in `results/line_conv_family.csv`.
3. Effective robustness (ER) = a model's accuracy on a slice minus what the line predicts from its clean accuracy.
4. Gap = mean ER of airbench94 minus mean ER of ResNet-18. The 95% interval (Welch) comes from the spread between seeds.

Logistic regression and three MLPs were trained first. They are not in the line, because a line through them misses conv32 by up to 13.8 points under Gaussian noise (`notes/predictions.md`).

## Layout

~~~
src/speedrun_tax/   data, models, train.py, eval (CIFAR-10-C), analysis (line, ER, verdict)
scripts/            train_ladder.py, sweep.sh, pod_resnet18_seeds.sh, run_airbench.py,
                    evaluate.py, plot_probit.py, verdict.py, plot_question1.py
tests/              pytest
results/            results.csv (one row per run and eval set), verdict_q1.txt, line fits, sweeps
figures/            plots
notes/              preregistration.md, predictions.md (hypotheses and verdicts), lr_sweep.md,
                    gpu_log.md
~~~

In `src/speedrun_tax/`, `third_party/airbench94.py` and the network in `models/airbench.py` are Keller Jordan's code (MIT license). Three lines of the first file are changed: the data folder (two lines) and the return value.

## Run

To check the verdict you need no GPU and no data, because all scores are in `results/results.csv`:

~~~bash
uv sync
uv run python scripts/verdict.py
~~~

To train and score the models again, get CIFAR-10-C from [Zenodo](https://zenodo.org/records/2535967) and unpack it to `data/CIFAR-10-C/`. CIFAR-10 downloads on first use.

~~~bash
uv run pytest
bash scripts/sweep.sh conv 32
uv run python scripts/train_ladder.py --arch conv --width 32 --lr 0.1 --final
uv run python scripts/run_airbench.py --seeds 0 1 2
uv run python scripts/evaluate.py checkpoints/<run_id>.pt
uv run python scripts/plot_probit.py --fit-arch conv resnet18 --name conv_family
uv run python scripts/plot_question1.py
~~~

`sweep.sh` tries five learning rates on the validation split. `--final` saves a checkpoint. `run_airbench.py` needs a CUDA GPU. `evaluate.py` scores a checkpoint on the clean test set and all 19 corruptions. `plot_probit.py` fits the lines. `plot_question1.py` prints the table above and draws both figures. `pod_resnet18_seeds.sh` trains and scores ResNet-18 seeds 3-9 on a GPU pod, with the recipe of seeds 0-2.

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
