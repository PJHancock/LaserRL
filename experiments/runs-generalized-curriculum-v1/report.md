# Generalized two-mirror experiment

## Held-out randomized-layout, random-start test

| Condition | Solves | Rate | Mean invalid actions |
| --- | ---: | ---: | ---: |
| one_shot | 0/192 | 0.0% | 59.0 |
| curriculum | 0/192 | 0.0% | 64.1 |
| route_bc_curriculum | 1/192 | 0.5% | 74.7 |

## Latest validation checkpoint and final test

| Condition | fixed_near | randomized_near | randomized_random_checkpoint | test_randomized_random |
| --- | ---: | ---: | ---: | ---: |
| one_shot | 0.0% | 0.0% | 0.0% | 0.0% |
| curriculum | 0.0% | 0.0% | 0.0% | 0.0% |
| route_bc_curriculum | 0.0% | 0.0% | 0.0% | 0.5% |

## Largest observed difficulty drop

No validation solve-rate drop was observed. The levels stayed at the performance floor or improved.

## Evaluation note

This run used the final randomized test bank in checkpoint progress measurements. No checkpoint was selected from those scores, but the test bank was repeatedly observed. The experiment script now creates a separate randomized random-start validation bank for checkpoint tracking and reserves the test bank for the final summary.

Progression detail is in `progress.csv`; per-episode final test results are in each condition/seed `test.csv`.
