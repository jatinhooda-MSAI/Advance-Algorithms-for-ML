# HW4: AutoML with a Genetic Algorithm and Bayesian Optimization

Tuning the mini-batch size (16 to 1024) and hidden activation (ReLU, sigmoid, tanh) of an MLP on Federated EMNIST digits, using validation macro-F1 as the objective.

- **Reference grid:** `run_grid.py` trains 13 batch sizes x 3 activations, used only to check the searches. Run it first.
- **Part 1 (Genetic algorithm):** `run_ga.py` runs the GA (roulette selection, one-point crossover, age-based selection) with a population of 12 for 15 generations.
- **Part 2 (Bayesian optimization):** `run_bo.py` runs BO with the bayesian-optimization package (5 random points + 25 iterations).
- **Final model:** `run_final.py --method ga` (or `--method bo`) retrains the chosen hyperparameters on train + validation and reports test macro-F1.
- **Validation tests:** `python -m experiments.exp_ga_validation` runs T1 to T5, `python -m experiments.exp_bo_validation` runs B1 to B3, and `python -m experiments.exp_objective_checks` runs O1 to O6.
- **Summary:** `summarize.py` collects all results and PASS/FAIL verdicts into `results/summary.md`.
- **BO noise variant (B3):** `run_bo.py --alpha 0.01 --tag bo_alpha`, then `run_final.py --B 22 --activation relu --tag bo_alpha`.

Run them in this order: grid, GA, BO, final, validation tests, summary. The tests read the results of the earlier runs. Each test script takes `--only` to run one test.

## Setup

```bash
pip install -r requirements.txt
```

Put the data in `data/Assignment3-data/`.

## Files

- `automl/`: data split, model and objective, GA, BO and plots
- `experiments/`: validation tests
- `results/`: results of every run (JSON and logs)
- `figures/`: all figures (.png)
- The data is not included.
