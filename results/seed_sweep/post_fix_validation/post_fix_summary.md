# Post-Fix Cumulative-Liquidity Repair -- Multi-Seed Validation

  Seed          PreFit         PostFit           Delta   Feas  HardV  ObligMet       INR pre      INR post  MechCnt   OtherAcct
----------------------------------------------------------------------------------------------------------------------------------
    42        -761,056        -582,523         178,534   True      0   5/5                 0             0        0   acc_a_usd
     1      -2,112,062      -3,612,573      -1,500,512   True      0   5/5                 0             0        0            
     2      -8,136,461      -7,511,286         625,175   True      0   5/5                 0             0        0acc_a_usd,acc_b_usd
     3      -3,200,437      -4,898,917      -1,698,480   True      0   5/5                 0             0        0            
     7      -3,174,349      -1,558,673       1,615,676   True      0   5/5        75,613,785             0        0acc_a_usd,acc_b_usd
    13        -826,401      -5,303,990      -4,477,590   True      0   5/5                 0             0        0   acc_a_usd
    21        -724,218      -2,021,193      -1,296,974   True      0   5/5                 0             0        0   acc_a_usd
    55      -1,189,375      -1,525,965        -336,590   True      0   5/5        13,053,915             0        0acc_a_usd,acc_b_usd
    89      -1,403,900      -3,522,367      -2,118,467   True      0   5/5        49,360,577             0        0   acc_b_usd
   144      -2,297,996      -3,155,385        -857,389   True      0   5/5         5,132,019             0        0   acc_a_usd

## Mechanism elimination check

- Seeds with a pre-fix INR cumulative-drain breach: 4
- Of those, fully eliminated post-fix (no cumulative-mechanism breach remains): 4
- Seeds with ANY cumulative-mechanism breach remaining post-fix (any account): 0

## Side-effect checks

- Seeds with hard_constraint_violations > 0: 0
- Seeds with obligations NOT fully met: 0
- Seeds with post-fix fitness WORSE than pre-fix: 7
- Seeds with any non-mechanism breach account (e.g. USD/BORROW-sizing, unrelated to this fix): 8

## Per-seed threshold breach detail

### seed 42
- acc_a_usd (USD): shortfall=138,836,565.28, ticks=4, window=[480-837]

### seed 1
- no threshold breaches

### seed 2
- acc_a_usd (USD): shortfall=326,392,895.92, ticks=5, window=[480-780]
- acc_b_usd (USD): shortfall=50,284.27, ticks=9, window=[660-853]

### seed 3
- no threshold breaches

### seed 7
- acc_a_usd (USD): shortfall=159,991,391.94, ticks=8, window=[571-780]
- acc_b_usd (USD): shortfall=57,523.39, ticks=18, window=[660-1080]

### seed 13
- acc_a_usd (USD): shortfall=130,699,403.13, ticks=2, window=[764-780]

### seed 21
- acc_a_usd (USD): shortfall=219,637,262.42, ticks=6, window=[580-700]

### seed 55
- acc_a_usd (USD): shortfall=226,893,309.87, ticks=10, window=[480-780]
- acc_b_usd (USD): shortfall=25,565.95, ticks=8, window=[660-855]

### seed 89
- acc_b_usd (USD): shortfall=57,523.39, ticks=18, window=[660-1080]

### seed 144
- acc_a_usd (USD): shortfall=353,739,425.64, ticks=11, window=[565-1080]
