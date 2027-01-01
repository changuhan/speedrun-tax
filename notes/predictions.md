## Template

```
## YYYY-MM-DD - box name
- H: what I expect, with a number, and why
- Test: the run or number that decides it
- Result:
- Verdict: supported or wrong, in one line
```

## 2026-12-14 - CIFAR-10-C check

- H: The CIFAR-10-C labels are the CIFAR-10 test labels in the same order, so each severity block is the same test set with only the images changed.
- Test: compare `labels[:10000]` with the test labels, and block 1 with block 2.
- Result: fog: (50000, 32, 32, 3) uint8 | labels: (50000,) uint8 | y_test: int64, labels[:10000] == y_test: True, block 1 == block 2: True
- Verdict: supported. Each block of 10,000 rows is the test set at one severity.

## 2026-12-15 - Logistic regression on CIFAR-10

- H: Logistic regression on raw pixels will get about 10% clean test accuracy, because the model has to guess among 10 labels.
- Test: clean test accuracy of the logreg ladder run (lr picked on val).
- Result: logreg, lr 0.003: test acc 0.4053, val acc 0.3996 (run logreg-s0-20261215-191754)
- Verdict: wrong by about 30 points. 10% is chance, what the untrained model gets; after training the model is far above chance.

## 2026-12-15 - CIFAR-10-C v0: MLP vs logreg

H: On fog and gaussian_noise, the MLP will stay about 11 percentage points ahead of logistic regression, matching the gap on the clean test set (0.5164 vs. 0.4053 = 11.1 points). This hypothesis is motivated by the strong correlation between in-distribution and out-of-distribution generalization reported by Miller et al. (2021).
- Test: for each model, the mean accuracy over its 10 CIFAR-10-C rows (2 corruptions x 5 severities). The gap supports H if it is between 9 and 13 points.
- Result: mean over 10 C rows: logreg 0.3709, MLP 0.4605, gap 8.96 points (clean gap 11.1). By severity, fog gap 11.3, 9.7, 7.8, 4.7, 1.2; gaussian_noise gap stays 10.7–11.4.
- Verdict: not supported. Did not expect underforming of the MLP on fog corruption.

## 2026-12-15 - MLP width 64 and 1024

- H: none. I forgot to write one before the run, so the lines below are observations, not a test.
- Result: clean test acc 0.4963 (w64), 0.5164 (w256), 0.5229 (w1024). Fog severity 5 drop: 22.6, 23.7, 24.1 points; gaussian_noise severity 5 drop: 0.3, 1.0, 1.4 points.
- Verdict: no test. Wider MLPs gain little clean accuracy (+0.7 points from 256 to 1024) and lose slightly more under heavy fog.

## 2026-12-17 - Conv32 against the 4-model line

- H: Against the line fit on logreg + 3 MLPs, conv32 will fall above the line on fog at severities 2–5, because fog is smooth, so local edges partly survive, while the MLPs and logreg compare raw pixel values that fog shifts everywhere.
  On gaussian_noise. it will fall below the line at every severity, because a 3x3 filter adds up only 27 values, so pixel noise does not cancel the way it does in a 3,072-pixel weighted sum.
- Test: ER per (corruption, severity) from `plot_probit.py --test-arch conv`. |ER| < 2 points counts as "on the line". Fog part supported if ER ≥ +2 on at least 3 of severities 2–5. Noise part supported if the chosen option holds on at least 3 of 5 severities.
- Result: conv32 clean 0.6869. ER (points) fog s1–s5: +0.03, +1.19, +1.14, +4.72, +5.52; gaussian_noise s1–s5: −1.14, −3.44, −8.87, −11.14, −13.76.
- Verdict: fog part not supported (ER ≥ +2 at 2 of 4; s2 and s3 are inside ±2). Noise part supported (ER ≤ −2 at 4 of 5), but s1 is on the line (−1.14), so "every severity" is wrong at s1. "The chosen option" in Test is ER ≤ −2, picked before the final run.

## 2026-12-20 - Logreg smoke run with a checkpoint
- H: The logreg run (lr 0.003, 10 epochs, batch 256, seed 0) will match the last clean run with these settings (logreg-s0-20261215-204829): 0.4053 on the clean test set and the same 10 CIFAR-10-C accuracies, because neither build changes how logreg is trained or scored. SoftmaxRegression is not an nn.Module, so evaluate_accuracy skips the mode switch, and save_checkpoint only reads the weights.
- Test: the clean row and the 10 CIFAR-10-C rows (fog and gaussian_noise, severity 1-5) of logreg-s0-20261220-125604 against logreg-s0-20261215-204829 in results.csv. Supported if all 11 numbers are the same.
- Result: all 11 are the same. Clean 0.4053. Fog 0.3984, 0.3707, 0.3492, 0.3199, 0.2674. Gaussian noise 0.4054, 0.4024, 0.4016, 0.3970, 0.3970.
- Verdict: supported. I filled in Test on 12/25, after the run. The rule was already in H.

## 2026-12-25 — Testing Model Performance on GPU
- H: Running the same Conv32 model on a GPU instead of a CPU will produce a clean test accuracy close to the CPU baseline of 0.6869 (68.69%). I expect the difference to be within 1 percentage point, with the GPU accuracy falling between 0.6769 and 0.6969.
- Test: Run the model on RunPod using GPU with seed 0 and no --augment flag. Compare the resulting clean test accuracy against the CPU baseline run conv32-s0-20261217-153112 (0.6869). The hypothesis is supported if the absolute difference is no greater than 0.01 (1 percentage point).
- Result: conv32-s0-20261225-034216 on an RTX A5000 (cuda, commit c5af5cd): clean 0.6868. CPU run: 0.6869. Difference 0.0001, one test image out of 10,000.
- Verdict: supported.

## 2026-12-25 — Data Augmentation and Model Accuracy
- H: Adding random cropping and horizontal flipping during training will improve the average CIFAR-10-C accuracy across all 95 corruption-severity combinations by approximately 2 percentage points compared with the baseline. I expect this improvement because random cropping and horizontal flipping encourage Conv32 to learn more spatially robust features rather than relying on specific object positions and orientations. I also expect clean test accuracy to remain approximately stable, with a possible small decrease.
- Test: Implement a data augmentation function and train the model using augmented training data. Compare its validation and test accuracy against the baseline model trained without augmentation.
- Result: 3 seeds on an RTX A5000 (commit c5af5cd), table in results/aug_conv32.csv. c_mean is the mean of the 95 CIFAR-10-C accuracies.
  No augmentation, seed 0 / 1 / 2: clean 0.6868, 0.6884, 0.6809. c_mean 0.5992, 0.5997, 0.5861.
  With augmentation: clean 0.6849, 0.6593, 0.6804. c_mean 0.5721, 0.5644, 0.5688.
  With minus without, in points: clean -0.19, -2.91, -0.05. c_mean -2.71, -3.53, -1.73.
- Verdict: wrong. c_mean went down on all three seeds, about 2.7 points on average. I expected it to go up by 2. Clean stayed about the same on seeds 0 and 2 and dropped 2.9 points on seed 1. I did not write a pass/fail rule in Test before the run, so the clean part is an observation, not a test. On seed 0 the last training loss was 1.03 with augmentation and 0.74 without, and Train[:5000] was 0.70 against 0.76, so 10 epochs may be too short for the augmented model.


## 2026-12-26 Resnet_18 performance on GPU 
- H: ResNet-18 (recipe, 30 epochs, --augment, seed 0) will reach a clean accuracy of 85% and a c_mean of 80%, because 30 epochs are not enough iterations to reach 93% accuracy (ResNet paper reference).
- Test: the clean row and the mean of the 95 CIFAR-10-C rows of the new resnet18aug-s0 run. Supported if clean is between 82% and 88% and c_mean is between 77% and 83%. Wrong otherwise. If clean is 93% or higher, the reason is wrong too. One seed, so differences under about 3 points are not tested.
- Result: resnet18aug-s0-20261226-094437 on an RTX A5000 (commit 49881f7): clean 0.9351, c_mean 0.7235. Seeds 1 and 2 were not part of the test: clean 0.9354 and 0.9367, c_mean 0.7243 and 0.7161.
- Verdict: wrong on both. Clean came out at 93.51%, above my 82–88% range, and c_mean at 72.35%, below my 77–83% range. Clean is above 93%, so my reason was wrong too: 30 epochs were enough.


## 2026-12-28 — airbench94 on 10 seeds
- H: Over seeds 0-9, the mean clean accuracy will match the paper: 93.25% with TTA off and 94.01% with TTA on, because this is the same training code and the same data. Only the GPU and the PyTorch version differ.
- Test: the mean of acc and the mean of acc_tta over the 10 rows of results/airbench94_runs.csv. Supported if the first is between 93.05% and 93.45% and the second is between 93.81% and 94.21%. Wrong otherwise.
- Result: seeds 0-9 on an RTX A5000 (commit 0ee719b): mean acc 93.23% (SD 0.15), mean acc_tta 93.98% (SD 0.10). The paper reports 93.25% and 94.01%.
- Verdict: supported. Both means are inside their ranges, 0.02 and 0.03 points below the paper.

## 2026-12-30 - Question 1: does airbench94 pay a robustness tax?
- H: H1 in notes/preregistration.md. airbench94 will score about 2 points below the line on the mean of the 75 slices.
- Test: the decision rule in section 5 of notes/preregistration.md, registered before scoring (https://osf.io/fpn9j).
- Result: 10 airbench94 runs, scored at commit 1d3c8e7. airbench94 minus ResNet-18 = -4.14 points, 95% interval -4.74 to -3.55. By kind: noise -25.1, blur +2.0, weather +1.2, digital 0.0.
- Verdict: tax. After the experiments, we found that airbench94 scored about 4.14 percentage points below ResNet-18 on CIFAR-10-C at the same clean accuracy, about twice the gap we predicted. All of this gap came from the noise corruptions. We currently hypothesize that whitening is responsible: it amplifies the differences between neighboring pixels that noise creates. The model never saw noise in training, so it may mistake these false differences for real edges. We cannot claim this yet, because airbench94 and ResNet-18 are different networks. Group C, the same network without whitening, will test it.

## 2026-12-31 - Question 2, whitening only: does turning it off close the gap?
- H: H3 in notes/preregistration.md. Turning off only whitening will close about half of the gap.
- Test: the decision rule in section 5 of notes/preregistration.md. The comparison code (c54d6b8) was pushed before we read the scores.
- Result: 10 runs of C, scored at commit fee2060. A minus C = -6.80 points, 95% interval -7.30 to -6.31. By kind: noise -35.8, blur +1.3, weather +0.7, digital -0.7.
- Verdict: H3 is partially supported. To make the comparison fair, we first tuned the learning rate and epochs of C on held-out training images, so that A and C had about the same clean accuracy (93.23% and 93.01%). A scored 6.80 points below C, and the whole 95% interval is below 0. Almost all of the difference came from the noise, as we predicted in notes/preregistration.md. Though, turning off whitening closed the whole gap, but we do not know yet which part causes the tax! Whitening filters or frozen layer or both?

## 2027-01-01 - Noise gain: does whitening amplify the noise in the first layer? 
- H: without whitening, c will amplify noise much less than a: its noise gain will be less than half of a (181). The reason is H3 in notes/preregistration.md. whitening turns up fine details, and the noise with it. 
- Test: noise_gain on 5,000 clean training images, for the first layer of 10 A runs and 10 C runs.
- Result: noise gain of A = 181.2 in all 10 runs, C = 2.7 (2.6 to 2.8), C with the settings of A = 2.8 (2.6 to 3.0).
- Verdict: H is supported. c and c with the settings of a both amplify the noise much less than a, so whitening is what amplifies the noise in the first layer. However, we do not know yet if this amplification causes the tax. We will test it by raising eps in first layer.
