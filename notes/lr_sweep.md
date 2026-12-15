# lr sweep, 2026-12-15

Rule, set before running: pick the highest val acc. If it is at the edge of the grid, run one more step past it.
Setup: 10 epochs, batch 256, seed 0, val = 5,000 images held out from train (split seed 0).

| arch | lr | val acc | last epoch loss |
| --- | --- | --- | --- |
| logreg | 0.001 | 0.3982 | 1.7710 |
| logreg | 0.003 | 0.3996 | 1.7213 |
| logreg | 0.01 | 0.3962 | 1.6853 |
| logreg | 0.03 | 0.3284 | 1.9559 (loss jumps up and down) |
| logreg | 0.1 | 0.2926 | 6.2056 (loss jumps up and down) |
| mlp256 | 0.001 | 0.3752 | 1.8143 |
| mlp256 | 0.003 | 0.4304 | 1.6449 |
| mlp256 | 0.01 | 0.4852 | 1.4515 |
| mlp256 | 0.03 | 0.5204 | 1.2370 |
| mlp256 | 0.1 | 0.4966 | 1.1734 |

Chosen: logreg lr = 0.003, mlp256 lr = 0.03. Neither is at the edge of the grid, so no extra runs.

- logreg 0.001, 0.003 and 0.01 are within 0.4 points of each other. The standard error of val acc on 5,000 images is about 0.7 points, so these three are a tie. The rule picks 0.003.
- My first logreg --final run used lr 0.03 by mistake. Its row stays in results.csv (run_id logreg-s0-20261215-191307). The logreg ladder row is the lr 0.003 run.
