# Multi-Seed Convergence/Stability Sweep -- Tier 1 Summary

Random baseline avg fitness (reused across all seeds): -470,326,105.73

  Seed  Baseline           Fitness  Feasible  HardViol     ThreshPen  Breaches  SinceImp
----------------------------------------------------------------------------------------
    42       yes       -761,056.27      True         0  1,195,868.06         0         1
     1               -2,112,061.88      True         0    659,694.41         1         1
     2               -8,136,461.46      True         0  3,095,132.37         2         0
     3               -3,200,437.16      True         0    137,518.15         1         0
     7               -3,174,349.19      True         0  1,400,787.00         2         1
    13                 -826,400.63      True         0    363,093.58         1         0
    21                 -724,218.19      True         0    215,308.75         1         4
    55               -1,189,375.25      True         0    954,882.74         2         1
    89               -1,403,899.53      True         0    280,456.14         2         0
   144               -2,297,996.43      True         0  1,856,076.53         2         2

## Threshold breaches by seed

### seed 42 (existing baseline)
- Existing baseline (seed 42), not rerun. Per-account final balances, structured threshold-breach detail, and wall-clock time were not persisted in structured form by the original run -- see results/report.md (Bank Balance Summary / Event Log) for the equivalent text-format detail.

### seed 1
- acc_a_usd (USD): shortfall=131,938,881.50, ticks=5, window=[480-780], draining_actions=2

### seed 2
- acc_a_usd (USD): shortfall=494,354,129.40, ticks=9, window=[480-780], draining_actions=1
- acc_b_usd (USD): shortfall=155,840,430.56, ticks=8, window=[660-938], draining_actions=1

### seed 3
- acc_a_usd (USD): shortfall=27,503,630.20, ticks=5, window=[480-820], draining_actions=2

### seed 7
- acc_a_usd (USD): shortfall=234,789,130.04, ticks=6, window=[564-780], draining_actions=2
- acc_d_inr (INR): shortfall=75,613,784.86, ticks=10, window=[904-1080], draining_actions=2

### seed 13
- acc_a_usd (USD): shortfall=72,618,716.46, ticks=8, window=[758-1080], draining_actions=2

### seed 21
- acc_a_usd (USD): shortfall=43,061,750.13, ticks=9, window=[758-1080], draining_actions=3

### seed 55
- acc_a_usd (USD): shortfall=183,144,198.26, ticks=6, window=[480-1080], draining_actions=3
- acc_d_inr (INR): shortfall=13,053,914.61, ticks=8, window=[941-1080], draining_actions=4

### seed 89
- acc_a_usd (USD): shortfall=26,474,882.61, ticks=2, window=[767-780], draining_actions=2
- acc_d_inr (INR): shortfall=49,360,576.68, ticks=8, window=[932-1080], draining_actions=3

### seed 144
- acc_a_usd (USD): shortfall=368,136,093.95, ticks=8, window=[480-780], draining_actions=2
- acc_d_inr (INR): shortfall=5,132,018.99, ticks=6, window=[960-1080], draining_actions=3

## Convergence / Tier-2 justification check

- New (non-baseline) runs: 9
- New runs with at least one threshold breach: 9
- Breaching runs still improving within the last 5 generations (generations_since_last_improvement < 5): 9 of 9
- Per the experiment design: Tier 2 (generations=80) is justified only if a meaningful fraction of breaching seeds are NOT yet plateaued (i.e. generations_since_last_improvement is small relative to total generations run). Inspect the per-seed table/JSON above before deciding whether to run it.