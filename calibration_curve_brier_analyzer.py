"""Probability calibration analysis, from scratch.

A forecast of 80 percent should come true about 80 percent of
the time.  This tool bins predictions, compares the average
forecast with the observed frequency in each bin, and scores
the gap with Brier score, log loss and calibration error.
"""

import math
import random


def brier_score(probabilities, outcomes):
    """Mean squared error between forecast probability and outcome."""
    return sum((p - y) ** 2 for p, y in zip(probabilities, outcomes)) / len(outcomes)


def log_loss(probabilities, outcomes, epsilon=1e-15):
    """Cross-entropy loss; punishes confident wrong forecasts hard."""
    total = 0.0
    for p, y in zip(probabilities, outcomes):
        p = min(max(p, epsilon), 1 - epsilon)
        total += y * math.log(p) + (1 - y) * math.log(1 - p)
    return -total / len(outcomes)


def calibration_bins(probabilities, outcomes, n_bins=10):
    """Group forecasts into bins with mean forecast vs observed rate."""
    bins = []
    for b in range(n_bins):
        low, high = b / n_bins, (b + 1) / n_bins
        members = [(p, y) for p, y in zip(probabilities, outcomes)
                   if low <= p < high or (b == n_bins - 1 and p == 1.0)]
        if members:
            bins.append({
                "range": (low, high),
                "count": len(members),
                "mean_forecast": sum(p for p, _ in members) / len(members),
                "observed_rate": sum(y for _, y in members) / len(members),
            })
    return bins


def expected_calibration_error(probabilities, outcomes, n_bins=10):
    """Weighted average gap between forecast and observed rate."""
    total = len(probabilities)
    return sum(
        (b["count"] / total) * abs(b["mean_forecast"] - b["observed_rate"])
        for b in calibration_bins(probabilities, outcomes, n_bins)
    )


def temperature_scale(probabilities, temperature):
    """Soften (T>1) or sharpen (T<1) probabilities via logit scaling."""
    scaled = []
    for p in probabilities:
        p = min(max(p, 1e-9), 1 - 1e-9)
        logit = math.log(p / (1 - p)) / temperature
        scaled.append(1 / (1 + math.exp(-logit)))
    return scaled


def simulate_forecasts(n=2000, seed=21, overconfidence=1.8):
    """True probabilities plus an overconfident model's forecasts."""
    rng = random.Random(seed)
    probabilities, outcomes = [], []
    for _ in range(n):
        true_p = rng.betavariate(2, 2)
        outcome = 1 if rng.random() < true_p else 0
        # Push forecasts away from 0.5 to simulate overconfidence.
        logit = math.log(true_p / (1 - true_p)) * overconfidence
        forecast = 1 / (1 + math.exp(-logit))
        probabilities.append(forecast)
        outcomes.append(outcome)
    return probabilities, outcomes


def report(name, probabilities, outcomes):
    print(f"{name}: Brier={brier_score(probabilities, outcomes):.4f} "
          f"log loss={log_loss(probabilities, outcomes):.4f} "
          f"ECE={expected_calibration_error(probabilities, outcomes):.4f}")


def main():
    probabilities, outcomes = simulate_forecasts()
    print("Calibration Curve Brier Analyzer")
    print("=" * 40)
    report("Overconfident model", probabilities, outcomes)
    print("\nReliability bins (forecast vs observed):")
    for b in calibration_bins(probabilities, outcomes):
        gap = b["observed_rate"] - b["mean_forecast"]
        print(f"  {b['range'][0]:.1f}-{b['range'][1]:.1f} n={b['count']:4d} "
              f"forecast={b['mean_forecast']:.2f} "
              f"observed={b['observed_rate']:.2f} gap={gap:+.2f}")
    print("\nAfter temperature scaling:")
    for temperature in (1.3, 1.6, 1.8, 2.2):
        scaled = temperature_scale(probabilities, temperature)
        report(f"  T={temperature}", scaled, outcomes)


if __name__ == "__main__":
    main()
