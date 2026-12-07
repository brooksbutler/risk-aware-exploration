# Sensitivity study

One-at-a-time variations around `lambda = [50,50,10,10]` and the baseline settings, 30 paired trials per row.
S: selfish planner. A: altruistic planner (value-based relatedness). E: equal-weight cooperative planner.

- Rounds: share of planning rounds (%) in which the altruistic plan attains a higher weighted social welfare than the selfish plan computed from the same state.
- Hazard zone: share of the hazard zone left unexplored at the end of a trial (%).
- Exposure: hazard exposure per robot of the higher- and lower-valued class along the executed paths.
- `R` is the number of hazards and `sigma_R` the length scale of the redundancy kernel. For `n` other than 4, half of the robots have value 50 and half have value 10.
- Stars on the A columns mark a significant difference from the selfish planner (* p < 0.05, ** p < 0.01; two-sided Wilcoxon signed-rank tests, Holm correction over the starred columns and the welfare gain of all rows).
- The last row is an ablation in which each robot is credited with its own marginal contribution to the information instead of the information of the team. It is not part of the correction family.

| Variation | Rounds | Hazard zone S | A | E | Exposure high S | A | E | Exposure low S | A | E |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 87 | 94 | 41** | 66 | 2.8 | 3.9** | 9.8 | 2.7 | 34.2** | 10.2 |
| kappa = 10 | 88 | 85 | 36** | 41 | 5.2 | 7.4** | 16.8 | 5.5 | 36.7** | 19.3 |
| kappa = 40 | 82 | 94 | 60** | 85 | 1.7 | 2.3** | 5.2 | 1.9 | 20.6** | 5.6 |
| beta = 0 | 82 | 77 | 33** | 36 | 2.8 | 4.1** | 7.5 | 2.6 | 11.2** | 6.7 |
| beta = 1 | 88 | 91 | 37** | 44 | 2.5 | 3.6** | 9.7 | 2.7 | 20.4** | 10.0 |
| beta = 10 | 85 | 94 | 67** | 83 | 4.1 | 5.4** | 10.2 | 4.5 | 38.7** | 10.7 |
| alpha = 0 | 86 | 94 | 41** | 65 | 2.9 | 4.2** | 9.5 | 2.6 | 33.4** | 10.9 |
| alpha = 5 | 86 | 94 | 41** | 66 | 2.8 | 4.0** | 9.3 | 2.8 | 33.8** | 10.7 |
| alpha = 20 | 87 | 94 | 42** | 64 | 2.8 | 3.8** | 10.2 | 2.7 | 33.3** | 10.9 |
| sigma_R = 0.05 | 86 | 94 | 42** | 66 | 2.7 | 4.2** | 9.7 | 2.8 | 33.1** | 10.3 |
| sigma_R = 0.2 | 88 | 93 | 43** | 64 | 2.8 | 3.9** | 10.0 | 2.9 | 32.6** | 11.1 |
| sigma_K = 0.07 | 76 | 97 | 80** | 94 | 2.5 | 3.5** | 7.3 | 2.3 | 22.5** | 6.4 |
| sigma_K = 0.15 | 91 | 67 | 11** | 18 | 3.4 | 4.4** | 11.5 | 3.5 | 24.9** | 11.4 |
| T = 2 | 92 | 93 | 42** | 63 | 2.9 | 4.1** | 11.0 | 2.7 | 33.4** | 10.4 |
| T = 5 | 88 | 93 | 42** | 66 | 2.8 | 3.6** | 9.3 | 3.0 | 33.8** | 11.3 |
| R = 1 | 84 | 94 | 39** | 66 | 1.5 | 1.9 | 5.2 | 1.6 | 17.8** | 5.8 |
| R = 3 | 91 | 92 | 44** | 67 | 4.2 | 6.0** | 13.2 | 4.4 | 46.6** | 13.8 |
| lambda = [20,20,10,10] | 76 | 94 | 58** | 66 | 2.8 | 5.6** | 9.8 | 2.7 | 19.0** | 10.2 |
| lambda = [250,250,10,10] | 90 | 94 | 35** | 66 | 2.8 | 3.4 | 9.8 | 2.7 | 41.9** | 10.2 |
| n = 2 | 81 | 96 | 82** | 93 | 2.8 | 2.8 | 5.1 | 3.9 | 19.3** | 6.5 |
| n = 6 | 89 | 89 | 22** | 36 | 2.6 | 5.2** | 12.8 | 2.6 | 30.5** | 12.2 |
| n = 8 | 95 | 85 | 10** | 17 | 3.1 | 5.7** | 14.4 | 2.7 | 32.9** | 17.3 |
| own information (ablation) | 80 | 94 | 94 | 94 | 2.8 | 2.8 | 2.9 | 2.7 | 2.8 | 2.7 |

## Value-based relatedness against equal weights

Paired differences between the altruistic and the equal-weight planner. Stars: * q < 0.05, ** q < 0.01 after Holm correction over the three columns and all rows.

| Variation | Hazard zone unexplored (points) | Exposure high (%) | Value-weighted exposure (%) | Total exposure (%) |
| --- | --- | --- | --- | --- |
| baseline | -25** | -60** | -9 | +90 |
| kappa = 10 | -5 | -56** | -29** | +22 |
| kappa = 40 | -25** | -57** | +1 | +112 |
| beta = 0 | -2 | -45** | -28** | +8 |
| beta = 1 | -7** | -63** | -34** | +22 |
| beta = 10 | -16** | -48** | +6 | +110 |
| alpha = 0 | -24** | -56** | -7 | +84 |
| alpha = 5 | -25** | -57** | -6 | +89 |
| alpha = 20 | -22** | -62** | -15* | +77 |
| sigma_R = 0.05 | -24** | -57** | -8 | +86 |
| sigma_R = 0.2 | -21** | -61** | -14* | +74 |
| sigma_K = 0.07 | -14** | -52** | -7 | +90 |
| sigma_K = 0.15 | -7** | -61** | -32** | +28 |
| T = 2 | -20** | -62** | -17** | +75 |
| T = 5 | -24** | -61** | -10 | +81 |
| R = 1 | -26** | -64** | -15 | +79 |
| R = 3 | -23** | -55** | -4 | +95 |
| lambda = [20,20,10,10] | -8** | -43** | +1 | +23 |
| lambda = [250,250,10,10] | -31** | -65** | -50** | +126 |
| n = 2 | -11** | -45** | +4 | +90 |
| n = 6 | -14** | -60** | -26** | +42 |
| n = 8 | -7** | -60** | -31** | +22 |

## Matched exploration

The altruistic planner at one risk weight against the equal-weight planner at a smaller one, paired over trials (uncorrected p-values).

| Comparison | Quantity | Equal weights | Altruistic | Difference (%) | p |
| --- | --- | --- | --- | --- | --- |
| A at kappa = 20 vs E at kappa = 10 | hazard zone unexplored (%) | 41 | 41 | 0 | 0.9 |
| A at kappa = 20 vs E at kappa = 10 | exposure, higher-valued | 16.8 | 3.9 | -77 | 1.9e-09 |
| A at kappa = 20 vs E at kappa = 10 | exposure, lower-valued | 19.3 | 34.2 | +77 | 1.9e-09 |
| A at kappa = 20 vs E at kappa = 10 | value-weighted exposure | 2069 | 1077 | -48 | 1.9e-09 |
| A at kappa = 20 vs E at kappa = 10 | total exposure | 72.3 | 76.2 | +5 | 0.1 |
| A at kappa = 40 vs E at kappa = 20 | hazard zone unexplored (%) | 66 | 60 | -8 | 0.0035 |
| A at kappa = 40 vs E at kappa = 20 | exposure, higher-valued | 9.8 | 2.3 | -77 | 1.9e-09 |
| A at kappa = 40 vs E at kappa = 20 | exposure, lower-valued | 10.2 | 20.6 | +102 | 1.9e-09 |
| A at kappa = 40 vs E at kappa = 20 | value-weighted exposure | 1187 | 638 | -46 | 5.6e-09 |
| A at kappa = 40 vs E at kappa = 20 | total exposure | 40.1 | 45.7 | +14 | 0.0043 |
