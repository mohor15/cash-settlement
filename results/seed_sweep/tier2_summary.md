# Tier 2 (80-Generation) Convergence Validation -- Summary

  Seed  Affected        Gen40Fit        Gen80Fit  LastImp  Plateau     INRchange
--------------------------------------------------------------------------------
     7      True      -3,174,349          57,602       74    False   disappeared
    55      True      -1,189,375      -1,136,716       76    False     decreased
    89      True      -1,403,900         -27,172       80    False     decreased
   144      True      -2,297,996      -2,094,798       74    False     decreased
     3     False      -3,200,437         418,694       76    False      appeared
    13     False        -826,401        -589,542       76    Falsenone_in_either
    21     False        -724,218        -611,298       80    Falsenone_in_either

## Internal consistency: gen-40 checkpoint vs Tier-1's recorded result

- seed 7: gen40=-3174349.189840325, tier1_best_fitness=-3174349.189840325 -> MATCH
- seed 55: gen40=-1189375.2470642447, tier1_best_fitness=-1189375.2470642447 -> MATCH
- seed 89: gen40=-1403899.5250332113, tier1_best_fitness=-1403899.5250332113 -> MATCH
- seed 144: gen40=-2297996.4281873945, tier1_best_fitness=-2297996.4281873945 -> MATCH
- seed 3: gen40=-3200437.1612821394, tier1_best_fitness=-3200437.1612821394 -> MATCH
- seed 13: gen40=-826400.6340551601, tier1_best_fitness=-826400.6340551601 -> MATCH
- seed 21: gen40=-724218.1892888024, tier1_best_fitness=-724218.1892888024 -> MATCH

## Breach / mechanism detail by seed

### seed 7 (affected)
- acc_a_usd (USD): shortfall=41,062,429.29, ticks=4, window=[600-780], mechanism_detected=True (drain_actions=3, later_obligation=True), lend_gaps=[{'time': 1005, 'amount': 94925783.53876299, 'need_time': None, 'gap': 0.0}, {'time': 1005, 'amount': 150000000.0, 'need_time': None, 'gap': 0.0}]

### seed 55 (affected)
- acc_a_usd (USD): shortfall=175,125,959.79, ticks=4, window=[480-780], mechanism_detected=False (drain_actions=2, later_obligation=False), lend_gaps=[{'time': 930, 'amount': 140848336.5734281, 'need_time': None, 'gap': 0.0}, {'time': 1050, 'amount': 124515583.50247438, 'need_time': None, 'gap': 0.0}]
- acc_d_inr (INR): shortfall=7,774,528.05, ticks=6, window=[960-1080], mechanism_detected=True (drain_actions=2, later_obligation=True), lend_gaps=[{'time': 630, 'amount': 1952811905.0105693, 'need_time': None, 'gap': 0.0}]

### seed 89 (affected)
- acc_a_usd (USD): shortfall=91,441,518.51, ticks=2, window=[755-780], mechanism_detected=True (drain_actions=2, later_obligation=True), lend_gaps=[{'time': 900, 'amount': 150000000.0, 'need_time': None, 'gap': 0.0}, {'time': 960, 'amount': 150000000.0, 'need_time': None, 'gap': 0.0}]
- acc_d_inr (INR): shortfall=2,994,265.14, ticks=9, window=[958-1080], mechanism_detected=True (drain_actions=3, later_obligation=True), lend_gaps=[{'time': 840, 'amount': 1476958001.2622676, 'need_time': None, 'gap': 0.0}]

### seed 144 (affected)
- acc_a_usd (USD): shortfall=366,820,209.47, ticks=8, window=[480-780], mechanism_detected=False (drain_actions=1, later_obligation=False), lend_gaps=[{'time': 1050, 'amount': 140372772.69712365, 'need_time': None, 'gap': 0.0}]
- acc_d_inr (INR): shortfall=2,596,052.01, ticks=6, window=[960-1080], mechanism_detected=False (drain_actions=2, later_obligation=False), lend_gaps=[{'time': 960, 'amount': 1850458453.1968467, 'need_time': None, 'gap': 0.0}]

### seed 3 (clean control)
- acc_a_usd (USD): shortfall=77,063.33, ticks=2, window=[1050-1080], mechanism_detected=True (drain_actions=2, later_obligation=True), lend_gaps=[{'time': 885, 'amount': 129450374.97970551, 'need_time': None, 'gap': 0.0}, {'time': 990, 'amount': 53305593.390415214, 'need_time': None, 'gap': 0.0}]
- acc_d_inr (INR): shortfall=11,321,802.86, ticks=7, window=[959-1080], mechanism_detected=True (drain_actions=3, later_obligation=True), lend_gaps=[{'time': 555, 'amount': 1443479122.1485772, 'need_time': None, 'gap': 0.0}]

### seed 13 (clean control)
- acc_a_usd (USD): shortfall=35,818,763.99, ticks=2, window=[549-780], mechanism_detected=False (drain_actions=1, later_obligation=True), lend_gaps=[{'time': 960, 'amount': 134666534.5501723, 'need_time': None, 'gap': 0.0}]

### seed 21 (clean control)
- acc_a_usd (USD): shortfall=35,701,120.80, ticks=2, window=[758-780], mechanism_detected=False (drain_actions=1, later_obligation=True), lend_gaps=[{'time': 885, 'amount': 142588856.4175372, 'need_time': None, 'gap': 0.0}]
