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

| arch | lr | val acc | last epoch loss |
| --- | --- | --- | --- |
| mlp64 | 0.001 | 0.3628 | 1.8265 |
| mlp64 | 0.003 | 0.4146 | 1.6660 |
| mlp64 | 0.01 | 0.4714 | 1.4928 |
| mlp64 | 0.03 | 0.4976 | 1.3303 |
| mlp64 | 0.1 | 0.4952 | 1.2887 |
| mlp1024 | 0.001 | 0.3878 | 1.7757 |
| mlp1024 | 0.003 | 0.4382 | 1.6124 |
| mlp1024 | 0.01 | 0.4916 | 1.4131 |
| mlp1024 | 0.03 | 0.5278 | 1.1701 |
| mlp1024 | 0.1 | 0.4886 | 1.1478 |

Chosen: mlp64 lr = 0.03, mlp1024 lr = 0.03. Neither is at the edge. For mlp64, 0.03 and 0.1 are 0.24 points apart, a tie; the rule picks 0.03

## conv32, 2026-12-17

| arch | lr | val acc | last epoch loss |
| --- | --- | --- | --- |
| conv32 | 0.001 | 0.3592 | 1.8457 |
| conv32 | 0.003 | 0.4672 | 1.5206 |
| conv32 | 0.01 | 0.5676 | 1.2093 |
| conv32 | 0.03 | 0.6404 | 0.9596 |
| conv32 | 0.1 | 0.6828 | 0.7421 |
| conv32 | 0.3 | 0.6564 | 0.8225 |

Chosen: conv32 lr = 0.1. In the first grid (0.001–0.1), 0.1 was at the edge, so I ran one more step, 0.3. It was lower (0.6564 vs 0.6828), so 0.1 stays.
