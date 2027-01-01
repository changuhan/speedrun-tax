# speedrun-tax

[airbench94](https://github.com/KellerJordan/cifar10-airbench) trains a CIFAR-10 model to 94% test accuracy in a few seconds on one GPU. While reading about it, I became curious about how a model trained this fast holds up on corrupted images, and started this project to find out. It compares airbench94 with a standard ResNet-18 on CIFAR-10-C at the same clean accuracy. If airbench94 scores lower, that gap is the "speedrun tax" in the name.

## Result

At the same clean accuracy, airbench94 is 4.1 points less accurate than ResNet-18 over the 15 CIFAR-10-C corruptions (95% interval 3.6 to 4.7, 10 seeds per model). The loss comes from noise, where the gap is 25 points. On blur and weather, airbench94 is 1 to 2 points better. The pre-registered hypothesis had predicted a gap of about 2 points. With one of its training tricks, whitening, turned off, the gap disappears.

<img src="figures/noise_example.png" width="760" alt="A photo of a ship, clean and with two kinds of weak noise. Both models reach 93% on clean images. With noise, airbench94 falls to 48% and 43%, ResNet-18 only to 76% and 82%.">

| Test images        | airbench94 | ResNet-18 | Gap at the same clean accuracy | 95% interval   |
| ------------------ | ---------- | --------- | ------------------------------ | -------------- |
| clean              | 93.2%      | 93.5%     |                                |                |
| all 15 corruptions | 67.1%      | 71.5%     | -4.1 points                    | -4.7 to -3.6   |
| noise              | 27.7%      | 52.7%     | -25.1 points                   | -27.2 to -22.9 |
| blur               | 71.1%      | 69.2%     | +2.0 points                    | +1.0 to +3.0   |
| weather            | 83.8%      | 82.9%     | +1.2 points                    | +0.8 to +1.6   |
| digital            | 76.1%      | 76.4%     | +0.0 points                    | -0.3 to +0.3   |

All scores are without test-time augmentation. In that setting airbench94 reaches 93.23% clean accuracy here, against 93.25% in the [paper](https://arxiv.org/abs/2404.00498). ResNet-18 trains on 45,000 images, with 5,000 held out for validation, and airbench94 trains on all 50,000. The decision rule was registered on [OSF](https://osf.io/fpn9j) before any airbench94 model was scored ([notes/preregistration.md](notes/preregistration.md)).

## Method

Robustness usually rises with clean accuracy, so raw CIFAR-10-C scores are not directly comparable between models. The comparison uses effective robustness ([Taori et al. 2020](https://arxiv.org/abs/2007.00644)), which is a model's accuracy under a corruption minus the accuracy expected from its clean accuracy. The expected value comes from a line fitted in probit space ([Miller et al. 2021](https://arxiv.org/abs/2107.04649)) on 16 standard runs, 6 of a small conv net and 10 of ResNet-18, with a separate line for each corruption and severity.

The reported gap is the mean effective robustness of airbench94 minus that of ResNet-18 over 75 slices (15 corruptions at 5 severities), with a Welch interval over seeds.

## Cause

The main suspect was whitening, the fixed first layer of airbench94. It amplifies small differences between neighboring pixels. Noise adds a different value to every pixel, while fog and brightness shift neighboring pixels by almost the same amount.

To test this, the same network was trained with only whitening off (10 seeds). It needs about 25 epochs instead of 9.9 to reach a similar clean accuracy (93.0%), but the gap to ResNet-18 disappears. At the same clean accuracy, airbench94 scores 6.8 points below this version (95% interval 6.3 to 7.3), almost all of it under noise (27.7% against 63.6%). With airbench94's own epochs and learning rate, the difference is still 6.0 points, so the longer training is not the reason.

The first layer of airbench94 amplifies noise 181 times relative to the image. Without whitening, it is 2.7 times ([results/noise_gain.txt](results/noise_gain.txt)).

Two things are still open. Turning whitening off also unfreezes the first layer, so it is not clear yet that the amplification itself causes the gap. The next experiment keeps whitening on and only lowers the amplification. Whitening also does not explain contrast, where both versions lose 9 to 10 points against ResNet-18.

<img src="figures/gap_by_corruption.png" width="760" alt="The gap for each of the 15 corruptions. The three kinds of noise are 23 to 29 points below zero and contrast is 9 points below zero. The others are between 3 points below and 6 points above zero.">

## Predictions

Hypotheses are committed to [notes/predictions.md](notes/predictions.md) or [notes/preregistration.md](notes/preregistration.md) before the runs that test them, with two early exceptions listed in [notes/method.md](notes/method.md). Several were wrong.

| Experiment                                             | Predicted       | Measured    |
| ------------------------------------------------------ | --------------- | ----------- |
| Logistic regression, clean accuracy                    | 10%             | 40.5%       |
| Random crop and flip on the small conv net, CIFAR-10-C | +2 points       | -2.7 points |
| ResNet-18 after 30 epochs, clean accuracy              | 85%             | 93.5%       |
| airbench94 against ResNet-18, CIFAR-10-C               | about -2 points | -4.1 points |
| Part of that gap that closes without whitening         | about half      | all of it   |

## Reproduce

Both verdicts can be recomputed from `results/results.csv` without a GPU or any data.

```bash
uv sync
uv run python scripts/verdict.py             # airbench94 against ResNet-18
uv run python scripts/verdict_whitening.py   # whitening on against off
```

Training and scoring from scratch are described in [notes/method.md](notes/method.md).

## Credits

This project builds on Keller Jordan's [airbench](https://github.com/KellerJordan/cifar10-airbench). `third_party/airbench94.py` and the network in `models/airbench.py` come from it (MIT license). CIFAR-10-C is by [Hendrycks & Dietterich 2019](https://arxiv.org/abs/1903.12261).
