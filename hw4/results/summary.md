# Results summary

* Ground-truth grid optimum: B=16 relu val F1 0.9639 (39 grid trainings)
* GA: last-generation best B=18 relu val F1 0.9650; best ever B=18 relu 0.9650; 72 fitness calls, 52 distinct configs
* BO: best B=18 relu val F1 0.9650 found at iteration 19 of 30; 20 distinct configs
* Final GA (B=18 relu, 39 epochs on train+val): test F1 seed 0 = 0.9750; over 5 seeds 0.9738 +/- 0.0012
* Final BO (B=18 relu, 39 epochs on train+val): test F1 seed 0 = 0.9750; over 5 seeds 0.9738 +/- 0.0012

## Validation verdicts

### exp_ga_validation.json (24/24 passed)

* **PASS** T1 roulette[raw] frequencies match probabilities: 31 x 200k spins: chi2 p-values uniform (KS p=0.14), p_max/p_min=1.57, draws of zero-probability members=0
* **PASS** T1 roulette[window] frequencies match probabilities: 31 x 200k spins: chi2 p-values uniform (KS p=0.17), p_max/p_min=1.69, draws of zero-probability members=0
* **PASS** T2 all-equal fitness -> uniform wheel (window would divide by 0): [0.25 0.25 0.25 0.25]
* **PASS** T2 all-zero fitness (every net diverged) -> uniform wheel: [0.333 0.333 0.333]
* **PASS** T2 NaN/inf fitness treated as 0: [0.    0.    0.417 0.583]
* **PASS** T2 single individual gets probability 1: [1.]
* **PASS** T2 negative fitness clipped to 0 in raw mode: [0. 1.]
* **PASS** T2 crossover cut is never 0 or L (children are never plain copies of distinct parents): 500 crossovers of all-0/all-1 parents
* **PASS** T2 crossover of identical parents returns the parent: 
* **PASS** T2 every bit string decodes inside [16,1024]; extremes hit the bounds exactly: log: 16..1024, linear: 16..1024, 582 distinct B reachable
* **PASS** T2 activation gene is an index (no invalid codes as with 2 bits for 3 values): ['relu', 'sigmoid', 'tanh']
* **PASS** T2 invalid GA settings are rejected: [{'pop_size': 1}, {'lifespan': 0}, {'p_mutation': 1.5}, {'generations': -1}]
* **PASS** T2 smallest legal population (2) runs: pop=2, gens=3
* **PASS** T2 generations=0 returns the best of the initial population: 
* **PASS** T2 objective that always fails (NaN) does not crash; fitness recorded as 0: 
* **PASS** T3 invariants hold in 50 full runs (pop size, age < lifespan, 4 births/gen, B in range, child = splice of parents): {'size': 0, 'age': 0, 'births': 0, 'genes': 0, 'bounds': 0}
* **PASS** T4 real-grid: GA search finds configs as good as random search (best-ever, equal distinct evals): median regret GA last-gen pick=0.0027, GA best ever=0.0015, RS same calls=0.0015, RS same distinct=0.0017; GA trains 50 distinct configs for 72 calls
* **PASS** T4 real-grid: age-based selection costs accuracy (last-gen pick worse than best ever): 48% of runs report a worse config than one they had already found
* **PASS** T4 bowl(B=64,tanh): GA search finds configs as good as random search (best-ever, equal distinct evals): median regret GA last-gen pick=0.0006, GA best ever=0.0001, RS same calls=0.0001, RS same distinct=0.0001; GA trains 52 distinct configs for 72 calls
* **PASS** T4 bowl(B=64,tanh): age-based selection costs accuracy (last-gen pick worse than best ever): 66% of runs report a worse config than one they had already found
* **PASS** T4 flat landscape: GA picks are unbiased (activation uniform, log2 B uniform): activation counts [33, 36, 31] chi2 p=0.83; log2B KS p=0.42
* **PASS** T5 window scaling climbs higher than raw F1 (raw F1 ~ uniform wheel): final population mean 0.9535 vs 0.9303
* **PASS** T5 without mutation the population loses diversity: distinct configs in last generation 2.4 vs 9.6
* **PASS** T5 age-based selection loses the best-ever individual less often with a longer lifespan: best lost by the final generation: life1 57%, life3 48%, life6 37%

### exp_bo_validation.json (8/8 passed)

* **PASS** B1 bounds decode to exactly 16 and 1024 (and slight overshoot is clipped): [(16, 'relu'), (1024, 'tanh'), (16, 'relu'), (1024, 'relu'), (1024, 'sigmoid')]
* **PASS** B1 our activation list is parsed as categorical (a 2-number list would silently become a float range): (0, 1) -> FloatParameter; ('relu', 'sigmoid', 'tanh') -> CategoricalParameter
* **PASS** B1 NaN/inf objective values are recorded as 0 and do not break the GP: first targets [0.0, 0.9, 0.0], 30 probes completed
* **PASS** B1 same random_state -> identical probe sequence (runs are reproducible): 30 probes
* **PASS** B1 zero initial points is rejected (GP needs data): 
* **PASS** B2 real-grid: BO (log) is at least as good as random search after 30 evaluations: BO log space: median regret 0.0002, within 0.001 in 70%, BO linear space: median regret 0.0049, within 0.001 in 10%, random search: median regret 0.0028, within 0.001 in 20%
* **PASS** B2 real-grid: log-space search beats linear-space (optimum is at the small-B end): 0.0002 vs 0.0049
* **PASS** B2 bowl(B=64,tanh): BO (log) is at least as good as random search after 30 evaluations: BO log space: median regret 0.0000, within 0.001 in 100%, BO linear space: median regret 0.0004, within 0.001 in 65%, random search: median regret 0.0008, within 0.001 in 60%
* (exploratory) B3 median final regret: {'noise=0.002, alpha=1e-06': 0.0007791030216286465, 'noise=0.002, alpha=0.01': 0.0, 'noise=0.01, alpha=1e-06': 0.007956289009219464, 'noise=0.01, alpha=0.01': 0.0027750346972312268}

### exp_objective_checks.json (10/10 passed)

* **PASS** O6 exact duplicates of training images in the test set do not inflate the test F1 (effect < 0.002): {'train_test': 5, 'val_test': 0, 'train_val': 8, 'test_rows_seen_in_training': 5}; test F1 all 0.9750 vs without the 5 duplicated rows 0.9749
* **PASS** O6 validation F1 is not wildly optimistic vs test F1 (|gap| < 0.02): val 0.9650 vs test 0.9738 (5 seeds); 100/100 writers appear in both train and validation (random split mixes writers)
* **PASS** O3 shuffled labels -> validation F1 at chance (<= 0.15) for every config: {'B=16 relu': 0.129, 'B=128 tanh': 0.127, 'B=1024 sigmoid': 0.0403, 'B=18 relu': 0.1325}
* **PASS** O1 seed noise is the same size as the gaps between the best ReLU configs (a plateau, not a peak): avg seed std 0.0021; pick B=18 relu = 0.9665+/-0.0012; not significantly different (Welch p>0.05) from: ['B=16 relu', 'B=24 relu']
* **PASS** O1 the activation choice is real: tanh and sigmoid at B=16 are significantly worse than the pick: {'B=16 tanh': 0.0, 'B=16 sigmoid': 0.0}
* **PASS** O2 larger learning rate shrinks the small-B advantage (gap F1(B=16) - F1(B=1024)): lr=0.03: gap 0.0782, lr=0.1: gap 0.0301, lr=0.3: gap 0.0174
* **PASS** O2 the best B does not move down as the learning rate grows: {0.03: 16, 0.1: 16, 0.3: 16}
* **PASS** O2 a learning rate that blows up (lr=50) is flagged as diverged, stopped at once, and scored 0: diverged=True, val_f1=0.0000 after 0 epochs
* **PASS** O4 doubling the epoch cap does not let any budget-limited config overtake the pick: pick 0.9650; B=1024 relu: 0.934->0.934, B=64 sigmoid: 0.930->0.934, B=256 sigmoid: 0.883->0.886, B=384 sigmoid: 0.838->0.880, B=512 sigmoid: 0.784->0.834, B=768 sigmoid: 0.580->0.837, B=1024 sigmoid: 0.434->0.797
* **PASS** O5 the first stopping rule produced false convergence at chance level; the final rule removes it: B with F1<0.1 under old rule: [192, 256, 384, 512, 768, 1024]; same B under final rule: [0.883, 0.883, 0.838, 0.784, 0.58, 0.434]
