# Multi-Armed Bandits

A modular reinforcement learning simulation for the k-armed bandit problem.
Benchmarks three strategies side-by-side: **ε-Greedy**, **UCB**, and **Gradient Bandit**.

## Problem Setup

- **k arms** (default: 10), each producing rewards drawn from N(μᵢ, 1)
- Each arm's true mean μᵢ is sampled from N(0, 1) at the start of every run
- Performance is averaged over 2000 independent runs, each 2000 steps long

## Project Structure

```
MultiArmedBandits/
├── main.py                        # Entry point / benchmark runner
├── requirements.txt
├── bandits/
│   ├── environment.py             # BanditEnvironment — the k-armed Gaussian bandit
│   ├── simulation.py              # run_simulation — runs episodes, returns statistics
│   ├── plotting.py                # plot_avg_reward — matplotlib visualisation
│   └── agents/
│       ├── base.py                # Agent — abstract base class
│       ├── epsilon_greedy.py      # EpsilonGreedyAgent
│       ├── ucb.py                 # UCBAgent
│       └── gradient_bandit.py    # GradientBanditAgent
```

## Quickstart

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the benchmark (defaults: k=10, 2000 runs, 2000 steps)
python main.py
```

The script prints a summary table and opens an interactive matplotlib figure with two panels:

- **Average reward** over time for each agent / parameter combination
- **% optimal action** selected over time for each agent / parameter combination

Each series is drawn as dots (one every 40 steps) with a polynomial best-fit curve in the same colour.
Marker shapes indicate the agent family:

| Shape       | Agent family    |
| ----------- | --------------- |
| ○ circle   | ε-Greedy       |
| △ triangle | UCB             |
| □ square   | Gradient Bandit |

## CLI Options

| Flag        | Default       | Description                                                  |
| ----------- | ------------- | ------------------------------------------------------------ |
| `--k`     | 10            | Number of arms                                               |
| `--runs`  | 2000          | Independent runs to average over                             |
| `--steps` | 2000          | Time steps per run                                           |
| `--save`  | *(display)* | Save plot to a file instead of displaying (e.g.`plot.png`) |
| `--seed`  | *(random)*  | Global RNG seed for reproducibility                          |

**Example — save the figure and fix the seed:**

```bash
python main.py --k 10 --runs 500 --steps 2000 --save results/plot.png --seed 42
```

## Agents and Parameters Benchmarked

### ε-Greedy

Sample-average action-value estimates. Explores uniformly at random with probability ε.

| ε   | Behaviour                                             |
| ---- | ----------------------------------------------------- |
| 0.0  | Pure greedy — always exploit                         |
| 0.01 | Near-greedy — 1% exploration                         |
| 0.1  | Balanced — 10% exploration (typically best long-run) |
| 0.2  | More exploration                                      |
| 0.5  | Half explore, half exploit                            |
| 1.0  | Pure random — always explore                         |

### UCB (Upper Confidence Bound)

Selects the arm with the highest upper confidence bound:
`Q(a) + c × sqrt(ln t / N(a))`. No randomness — exploration is driven by
uncertainty. Arms that have never been pulled are always tried first.

| c   | Behaviour                                   |
| --- | ------------------------------------------- |
| 0.5 | Low exploration — trusts estimates quickly |
| 1.0 | Moderate exploration                        |
| 2.0 | High exploration — theoretically motivated |

### Gradient Bandit

Maintains a *preference* H(a) per arm and selects actions via a softmax.
Updates preferences by stochastic gradient ascent using a running-average
reward as a baseline. The learning rate α controls how quickly preferences
shift.

| α  | Behaviour                             |
| --- | ------------------------------------- |
| 0.1 | Slow, stable updates                  |
| 0.2 | Moderate learning rate                |
| 0.5 | Aggressive updates — can be unstable |

## Adding a New Agent

1. Create `bandits/agents/your_agent.py` and subclass `Agent`:

```python
from bandits.agents.base import Agent

class YourAgent(Agent):
    def _reset(self) -> None:
        # initialise your state here
        ...

    def select_action(self) -> int:
        # return an arm index
        ...

    def update(self, action: int, reward: float) -> None:
        # update your estimates
        ...
```

2. Export it from `bandits/agents/__init__.py`.
3. Instantiate it in `main.py` alongside the existing agents.  Use a label
   prefix that matches an entry in `plotting._MARKER_MAP` (or add a new one)
   to get the right marker shape.

No other files need to change.

# Sample output

![1783546554625](image/README/1783546554625.png)
