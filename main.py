"""
main.py — Multi-Armed Bandit benchmark entry point.

Benchmarks ε-Greedy, UCB, and Gradient Bandit strategies side-by-side on a
k-armed Gaussian bandit (k=10 by default).

Usage
-----
    python main.py                        # defaults: k=10, 500 runs, 2000 steps
    python main.py --k 5                  # change number of arms
    python main.py --runs 200             # fewer averaging runs (faster)
    python main.py --save plot.png        # save figure instead of displaying
    python main.py --seed 42              # reproducible results
"""

import argparse
import time

from bandits.agents.epsilon_greedy import EpsilonGreedyAgent
from bandits.agents.ucb import UCBAgent
from bandits.agents.gradient_bandit import GradientBanditAgent
from bandits.environment import BanditEnvironment
from bandits.plotting import plot_avg_reward
from bandits.simulation import run_simulation

# ── Hyperparameter sweeps ─────────────────────────────────────────────────────

EPSILONS     = [0.0, 0.01, 0.1, 0.2, 0.5, 1.0]
UCB_C_VALUES = [0.5, 1.0, 2.0]
GRAD_ALPHAS  = [0.1, 0.2, 0.5]

DEFAULT_K     = 10
DEFAULT_RUNS  = 2000
DEFAULT_STEPS = 2000


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-Armed Bandit Benchmark — ε-Greedy, UCB, Gradient Bandit"
    )
    parser.add_argument("--k",     type=int,   default=DEFAULT_K,
                        help="Number of arms (default: 10)")
    parser.add_argument("--runs",  type=int,   default=DEFAULT_RUNS,
                        help="Independent runs to average over (default: 2000)")
    parser.add_argument("--steps", type=int,   default=DEFAULT_STEPS,
                        help="Time steps per run (default: 2000)")
    parser.add_argument("--save",  type=str,   default=None,
                        help="Save plot to this path instead of displaying (e.g. plot.png)")
    parser.add_argument("--seed",  type=int,   default=None,
                        help="Global RNG seed for reproducibility")
    return parser.parse_args()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _run(label: str, agent, env, runs: int, steps: int) -> dict:
    """Run a simulation, print a summary row, and return the result dict."""
    t0 = time.perf_counter()
    result = run_simulation(agent, env, n_runs=runs, n_steps=steps)
    elapsed = time.perf_counter() - t0
    final_reward  = result["avg_reward"][-1]
    pct_optimal   = result["avg_optimal"][-1] * 100
    print(f"  {label:<28}  reward={final_reward:.4f}  "
          f"optimal={pct_optimal:5.1f}%  ({elapsed:.1f}s)")
    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    print(f"k={args.k} arms | {args.runs} runs | {args.steps} steps | seed={args.seed}")

    env = BanditEnvironment(k=args.k, seed=args.seed)
    results: dict[str, dict] = {}

    # ── ε-Greedy ──────────────────────────────────────────────────────────────
    print("\n── ε-Greedy ──────────────────────────────────────────────────────")
    for eps in EPSILONS:
        label = f"ε = {eps:.2f}"
        agent = EpsilonGreedyAgent(k=args.k, epsilon=eps, seed=args.seed)
        results[label] = _run(label, agent, env, args.runs, args.steps)

    # ── UCB ───────────────────────────────────────────────────────────────────
    print("\n── UCB ───────────────────────────────────────────────────────────")
    for c in UCB_C_VALUES:
        label = f"UCB c={c}"
        agent = UCBAgent(k=args.k, c=c, seed=args.seed)
        results[label] = _run(label, agent, env, args.runs, args.steps)

    # ── Gradient Bandit ───────────────────────────────────────────────────────
    print("\n── Gradient Bandit ───────────────────────────────────────────────")
    for alpha in GRAD_ALPHAS:
        label = f"Gradient α={alpha}"
        agent = GradientBanditAgent(k=args.k, alpha=alpha, use_baseline=True, seed=args.seed)
        results[label] = _run(label, agent, env, args.runs, args.steps)

    # ── Plot ──────────────────────────────────────────────────────────────────
    print("\n─────────────────────────────────────────────────────────────────")
    print("Plotting…")
    plot_avg_reward(
        results,
        title="Multi-Armed Bandit Benchmark — ε-Greedy (○)  UCB (△)  Gradient (□)",
        save_path=args.save,
    )


if __name__ == "__main__":
    main()
