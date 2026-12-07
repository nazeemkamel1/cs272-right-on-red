600 episodes per method, from 6 files

| Method | Return | Collision | Success | Timeout | Requests | Bits |
|---|---|---|---|---|---|---|
| planner, no communication | 0.278 ± 0.050 | 4.3% | 95.7% | 0.0% | 0.0 | 0.0 |
| planner, full communication | 0.446 ± 0.033 | 1.8% | 98.2% | 0.0% | 8.9 | 17.7 |
| planner, random request | 0.396 ± 0.038 | 2.5% | 97.5% | 0.0% | 3.6 | 7.3 |
| gap driver, none | -1.100 ± 0.107 | 27.7% | 71.5% | 0.8% | 0.0 | 0.0 |
| gap driver, oracle | 0.329 ± 0.018 | 0.0% | 90.7% | 9.3% | 0.0 | 0.0 |

Paired difference against the planner without communication (same episodes):

| Method | Return | Collision (points) |
|---|---|---|
| planner, full communication | +0.169 ± 0.049 | -2.5 ± 0.8 |
| planner, random request | +0.118 ± 0.049 | -1.8 ± 0.8 |
