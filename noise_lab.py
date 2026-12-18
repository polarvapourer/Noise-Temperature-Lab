# @Author: Ibrahim Bashir
# @Date: 18 December 2026
# @Version: 1.0.0
# This script contains helpers for the noise-as-temperature toy experiment.

import time

import numpy as np

# Five made-up words and their made-up scores. A higher score means the
# imaginary model likes that word more.
WORDS = ["cat", "dog", "bird", "fish", "frog"]
SCORES = np.array([2.0, 1.5, 1.0, 0.5, 0.0])


def softmax(scores, temperature):
    # Turn scores into probabilities. Low temperature favours the top word.
    if temperature <= 0:
        raise ValueError("Temperature must be above zero.")
    # Dividing by the temperature stretches or squeezes the gaps between scores.
    scaled = scores / temperature
    # Subtracting the biggest value stops exp() from overflowing on big numbers.
    scaled = scaled - scaled.max()
    exps = np.exp(scaled)
    return exps / exps.sum()


def top_share(noisy_scores):
    # Given one row of scores per noisy copy, return how often each word wins.
    # argmax picks the position of the highest score in each row.
    winners = np.argmax(noisy_scores, axis=1)
    counts = np.bincount(winners, minlength=noisy_scores.shape[1])
    return counts / len(winners)


def gaussian_shares(scores, sigma, copies, rng):
    # Add bell-curve noise to the scores, then count the winners.
    noise = rng.normal(0.0, sigma, size=(copies, len(scores)))
    return top_share(scores + noise)


def gumbel_shares(scores, scale, copies, rng):
    # Control: Gumbel noise makes the winner follow softmax at temperature = scale.
    noise = rng.gumbel(0.0, scale, size=(copies, len(scores)))
    return top_share(scores + noise)


def best_temperature(shares, scores):
    """Find the temperature whose softmax probabilities sit closest to the shares.

    Returns (temperature, gap). The gap is the total variation distance:
    0 means identical, 1 means completely different.
    """
    best_t = None
    best_gap = None
    # Try every temperature from 0.02 up to 6.00 in steps of 0.01.
    for temperature in np.arange(0.02, 6.0, 0.01):
        probs = softmax(scores, temperature)
        gap = 0.5 * np.abs(probs - shares).sum()
        if best_gap is None or gap < best_gap:
            best_t, best_gap = float(temperature), float(gap)
    return best_t, best_gap


def run_experiment(noise_sizes, copies=20000, seed=0):
    # Run both noise types for each noise size and return a list of result rows.
    rng = np.random.default_rng(seed)
    rows = []
    for size in noise_sizes:
        g_t, g_gap = best_temperature(gaussian_shares(SCORES, size, copies, rng), SCORES)
        u_t, u_gap = best_temperature(gumbel_shares(SCORES, size, copies, rng), SCORES)
        rows.append(
            {"size": size, "gauss_t": g_t, "gauss_gap": g_gap, "gumbel_t": u_t, "gumbel_gap": u_gap}
        )
    return rows


def time_costs(rows=2000, cols=512, repeats=100, sigma=0.5, seed=0):
    """Time one ordinary sample against one noisy copy on a stand-in 'layer'.

    Returns (ordinary_ms, noisy_ms). The layer is one random matrix, so this
    only hints at the cost, it does not measure a real language model.
    """
    rng = np.random.default_rng(seed)
    weights = rng.normal(size=(rows, cols))
    x = rng.normal(size=cols)

    start = time.perf_counter()
    for _ in range(repeats):
        probs = softmax(weights @ x, 1.0)
        rng.choice(rows, p=probs)  # ordinary draw from the probabilities
    ordinary_ms = (time.perf_counter() - start) / repeats * 1000

    start = time.perf_counter()
    for _ in range(repeats):
        noisy = weights + rng.normal(0.0, sigma, size=weights.shape)  # a noisy copy
        int(np.argmax(noisy @ x))  # always take the top word
    noisy_ms = (time.perf_counter() - start) / repeats * 1000
    return ordinary_ms, noisy_ms
