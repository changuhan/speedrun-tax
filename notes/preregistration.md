# Pre-registration v1: does airbench94 pay a robustness tax?

Written on 2026-12-29, before any airbench94 model was scored on CIFAR-10-C.
After this file is pushed, nothing above "Amendments" changes. Later changes go there, with the date and the reason.

## 1. What I have already seen

- Clean accuracy of the 10 airbench94 checkpoints (seeds 0-9, commit 0ee719b): mean 93.23% with TTA off, SD 0.15.
- CIFAR-10-C scores of 9 standard models: conv32, conv32 with augmentation and ResNet-18, 3 seeds each.
- The 95 lines fitted on those 9 models: `results/line_conv_family.csv`, commit 700baf6.
- Not seen: any CIFAR-10-C score of any airbench94 model. `results/results.csv` has no airbench94 row.

## 2. Questions and hypotheses

Question 1. Does airbench94 score lower on CIFAR-10-C than standard conv nets with the same clean accuracy?

- H1: airbench94 will score below the line by about 2 points on the mean of the 75 slices, because its tricks (whitening, identity init, scalebias, Lookahead and alternating flip) were chosen for speed and clean accuracy, not for corruption robustness.

Question 2. If there is a gap, do the speed tricks cause it?

- H2: Removing Airbench's speed-optimization techniques improves CIFAR-10-C robustness, even when clean accuracy is matched.
- H3: Turning off only whitening will close about half of the gap (from about -2 points to about -1), mainly under noise, because whitening turns up the faint fine detail in an image. Added noise sits mostly in that fine detail, so whitening turns it up too.

## 3. What I measure

- ER of one run on one slice = its accuracy minus the accuracy that the line predicts at the run's own clean accuracy, in points.
- Primary number of a run: its mean ER over the 75 benchmark slices (15 corruptions x 5 severities). speckle_noise, gaussian_blur, spatter and saturate are left out.
- TTA is off for every model.

## 4. Models

| Group | Recipe | Seeds |
| --- | --- | --- |
| Standard models, for the line | conv32; conv32 with augmentation; ResNet-18 | 3; 3; 10 |
| A: airbench94 | all tricks on, 9.9 epochs | 10 (0-9), already trained |
| B: tricks off | the same network with whitening, identity init, scalebias, Lookahead and alternating flip off, 45 epochs | 10 (0-9) |
| C: only whitening off | the same network | 10 (0-9) |

- airbench94 runs never enter the line.
- The learning rate of B and C, and the epochs of C, are chosen on 5,000 held-out training images, never on the test set or CIFAR-10-C.
- The mean clean accuracy of B and of C must be within 0.3 points of A. If it is not, change the epochs and train again before reading any CIFAR-10-C score of B or C.

Standard runs in the line today: conv32-s0-20261225-034216, conv32-s1-20261225-034749, conv32-s2-20261225-035005, conv32aug-s0-20261225-034349, conv32aug-s1-20261225-034917, conv32aug-s2-20261225-035128, resnet18aug-s0-20261226-094437, resnet18aug-s1-20261226-100521, resnet18aug-s2-20261226-102137.

## 5. Decision rules

Question 1. Take the mean primary number of A minus the mean primary number of the ResNet-18 runs, with a Welch 95% interval (`scipy.stats.ttest_ind` with `equal_var=False`).

- Tax: the whole interval is below 0.
- More robust: the whole interval is above 0.
- No tax that matters: the interval includes 0, and its lower end is above minus 1.0 points.
- Undecided: anything else.

The ResNet-18 runs are in this comparison because they set the line near 93% clean, so their spread is the line's uncertainty there.

Question 2. The same interval for A minus B, and for A minus C.

- The tricks lower robustness: the whole interval of A minus B is below 0.
- Whitening lowers robustness: the whole interval of A minus C is below 0.

## 6. Exclusions

- Runs from uncommitted code (`git_commit` ends in `-dirty`), runs that crash or give NaN, and runs without all 96 rows.
- Each airbench94 clean row must be within 0.1 points of `acc` in `results/airbench94_runs.csv`. If it is not, the evaluation is broken: fix it and score again before reading any CIFAR-10-C number.
- No run is left out because of its CIFAR-10-C score.

## 7. Sample size

- 10 seeds each for A, B and C.
- ResNet-18: 10 seeds. With 3 seeds the interval of question 1 will be about +-1.2 points; with 10 seeds, about +-0.5.
- Any new ResNet-18 seed uses the recipe of seeds 0-2 and is trained before any airbench94 CIFAR-10-C score is read. The line is then fitted again on all 16 standard runs.

## 8. Secondary analyses (they cannot change the verdict)

- Mean ER for each kind of corruption. H3 expects A minus C to be most negative for noise.
  - noise: gaussian_noise, shot_noise, impulse_noise
  - blur: defocus_blur, glass_blur, motion_blur, zoom_blur
  - weather: snow, frost, fog, brightness
  - digital: contrast, elastic_transform, pixelate, jpeg_compression
- A minus B on each slice in plain accuracy, without the line.
- All 95 slices instead of 75, and TTA on.

## Known limits

- The standard models sit at only two places on the clean axis (66-69% and 93.5-93.7%), so a high r does not show that the relation is straight in between.
- 19 of the 95 lines slope down: there, models with better clean accuracy do worse.
- airbench94 and ResNet-18 are different networks, so question 1 alone cannot blame the tricks. Question 2 can.
- A, B and C all use label smoothing 0.2 and ResNet-18 does not, so question 2 does not test label smoothing.

## Amendments

- 2026-12-29, before any airbench94 model was scored on CIFAR-10-C. The first push (1b6ef93) still had open fields. Filled in: the commit of the line, 10 ResNet-18 seeds, 0.3 points for matched clean accuracy, and 1.0 point for the smallest tax that matters. Added: the new fit on 16 runs, the corruptions in each kind, and the limit about label smoothing.
- 2026-12-29, still before any airbench94 model was scored on CIFAR-10-C. Two facts about the training data were missing. No question, hypothesis or decision rule changes.
  - airbench94 trains on all 50,000 training images. The standard models train on 45,000, because 5,000 are held out for validation. So question 1 also compares two amounts of training data. The line corrects for clean accuracy, but not for anything else that the extra images change.
  - The 5,000 held-out images are used only to choose the learning rate and the epochs of B and C. Their final runs train on all 50,000 images, like A, so question 2 does not have this problem.
- 2026-12-30, still before any airbench94 model was scored on CIFAR-10-C. This entry records a lost run and fills gaps in the text. No question, hypothesis or decision rule changes.
  - The line: for each slice, both accuracies go through the probit function (the inverse of the normal CDF). Then one straight line is fitted by least squares, with each run as one point. ER stands for effective robustness. The code is `fit_all` in `src/speedrun_tax/analysis/probit.py`.
  - Epochs of B and C: the 0.3-point check in section 4 uses clean test accuracy. If it fails, the new number of epochs depends on the clean test set, although section 4 says "never on the test set". It never depends on CIFAR-10-C.
  - Other scores I had seen: logistic regression, three MLPs, and an earlier CPU run of conv32 seed 0. None of them is in the line. The line uses conv nets only, because a line through logistic regression and the MLPs missed conv32 by up to 13.8 points under Gaussian noise (`notes/predictions.md`, 2026-12-17).
  - Lost run: on Dec 29 I trained ResNet-18 seeds 3-9, but I shut the pod down before copying the results. In the logs I had seen some results, including the clean accuracy (93.64%) and the fog and Gaussian-noise accuracies of seed 5. Nothing was decided from them. On Dec 30 the seeds are trained again with the same script (`scripts/pod_resnet18_seeds.sh`) and the same training code.
  - Scoring device: the airbench94 checkpoints are scored on a Mac (`mps` or `cpu`, float32), not on the GPU that trained them. The 0.1-point check in section 6 guards this.
  - Code for the verdict: `scripts/verdict.py` computes the primary numbers, the interval and the verdict. It is pushed before the first airbench94 model is scored.
  - Planned check of the line: after the verdict of question 1, I will train VGG-16 with batch norm (3 seeds) with the ResNet-18 recipe and report its ER. This does not change the verdict of question 1.
- 2026-12-30, second entry, still before any airbench94 model was scored on CIFAR-10-C. It adds reasons, limits and one extra check that were missing. No question, hypothesis or decision rule changes.
  - New data: ResNet-18 seeds 3-9 are trained and scored, and the line is fitted again on all 16 standard runs (`results/line_conv_family.csv`). I had these results when I pushed this entry.
  - Why 15 corruptions: they are the benchmark set of Hendrycks and Dietterich (2019, arXiv 1903.12261), who also made CIFAR-10-C. The other 4 are the extra corruptions that they give for validation. All 95 slices stay a secondary analysis.
  - Limit of question 2: B trains for 45 epochs and A for 9.9. The learning rate of B and C, and the epochs of C, can also differ from A. So A minus B and A minus C compare whole recipes at the same clean accuracy. They do not separate the tricks from the training time.
  - Epochs of B and C: I will report every number of epochs that I try, not only the last one.
  - Extra check for question 1 (it cannot change the verdict): a bootstrap. Resample the seeds within each group (conv32, conv32 with augmentation, ResNet-18, airbench94), fit the lines again and compute A minus ResNet-18 again, 10,000 times. The Welch interval takes the fitted line as given; this check does not.
- 2026-12-31, after the verdict of question 1, before any b or c model is trained. Section 4 says only whitening off but does not say what that means. no question, hypothesis or decision rule changes. 
  - Frozen patch-whitening initialization off: the first conv keeps its shape (24 filters, 2*2). its weights start from PyTorch's default init and are trained for all epochs. Its bias starts from zero, as in A, and is trained for all epochs. In C the other four tricks stay on. 
  - Why I do not only unfreeze it: the weights would still start from the whitening values, so whitening would be only half off.
- 2026-12-31(second entry): before any b or c model is trained. How I choose the setting of c, and one extra group. No question or hypothesis or decision rule changes. The tuning runs trains on 45,000 images and are scored on the 5,000 held_out images, TTA off 
  - Learning rate of c: 6, 9, 11.5 at 16 epochs, 3 seeds each. The best mean wins.
  - Epochs of c: 10, 12, 14, 16, 18, 20, 25, and 30, 5 seeds each. The mean closest to A wins.
  - Extra group: c with the settings of a (lr 11.5, 9.9 epochs, 10 seeds, all 50,000 images). Only whitening differs from A, but the clean accuracy can differ too.
  - A is trained again on the same 45,000 images (9.9 epochs, 10 seeds). If the winner is the lowest or highest value of a list, I also try the next value beyond it. 
  - Check, written after I saw the learning rate results at 16 epochs: the best learning rate can depend on the epochs. So I also run 6 and 11.5 at 10 epochs and at the chosen epochs, 5 seeds each. It does not change my choice.
