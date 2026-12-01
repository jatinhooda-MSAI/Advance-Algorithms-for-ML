# HW3: Federated Learning and Differential Privacy

FedAvg and differential privacy on Federated EMNIST (100 clients, 62 classes), using a 2-layer fully connected network written in NumPy.

- **Part 1.1 (FedAvg):** `run_experiments.py --what part1` trains with 10% of clients per round (E = 5, 300 rounds). `--what sweep` compares different C and E.
- **Part 1.2 (Ray):** `ray_fedavg.py` runs 4 clients per round as parallel Ray actors (200 rounds).
- **Part 2 (Differential privacy):** `run_experiments.py --what part2` adds Laplace noise to the client images for 10 noise scales.
- **Validation tests:** `run_experiments.py --what tests` runs tests T1 to T11; `ray_fedavg.py` also runs R1 and R2.
- **Figures:** `make_plots.py` makes all plots.

## Setup

```bash
pip install numpy matplotlib ray
```

Put the data in `data/Assignment3-data/` and run each script with `--data data/Assignment3-data`.

## Files

- `fl_core.py`: data split, model, FedAvg and Laplace noise
- `results/`: results of every run (JSON)
- `figures/`: all figures (.png)
- The data is not included.
