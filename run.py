# @Author: Ibrahim Bashir
# @Date: 18 December 2026
# @Version: 1.0.0
# Terminal program: noise size versus best-fitting temperature.

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, never open a window
import matplotlib.pyplot as plt

from noise_lab import SCORES, WORDS, best_temperature, run_experiment, softmax, time_costs

NOISE_SIZES = [0.25, 0.5, 1.0, 1.5, 2.0]


def resource_path(name):
    """Find a bundled file, both when run as a script and as a PyInstaller .exe."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
    return base / name


def save_plot(rows, path):
    """Plot noise size against the best-fitting temperature."""
    sizes = [r["size"] for r in rows]
    plt.figure(figsize=(6, 4))
    plt.plot(sizes, [r["gauss_t"] for r in rows], "o-", label="Gaussian noise")
    plt.plot(sizes, [r["gumbel_t"] for r in rows], "s--", label="Gumbel noise (control)")
    plt.xlabel("Noise size")
    plt.ylabel("Best-fitting temperature")
    plt.title("Noise size as a temperature knob (toy)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def main():
    print("Noise-as-temperature toy")
    print("Words and scores:", ", ".join(f"{w}={s}" for w, s in zip(WORDS, SCORES)))
    print("Probabilities at temperature 1:", softmax(SCORES, 1.0).round(3))
    print()

    rows = run_experiment(NOISE_SIZES)
    print(f"{'noise':>6} | {'Gaussian T':>10} {'gap':>6} | {'Gumbel T':>9} {'gap':>6}")
    for r in rows:
        print(
            f"{r['size']:>6.2f} | {r['gauss_t']:>10.2f} {r['gauss_gap']:>6.3f} |"
            f" {r['gumbel_t']:>9.2f} {r['gumbel_gap']:>6.3f}"
        )

    plot_path = Path("noise_lab_plot.png").resolve()
    save_plot(rows, plot_path)
    print(f"\nPlot saved to {plot_path}")

    ordinary_ms, noisy_ms = time_costs()
    print(f"\nOne ordinary sample: {ordinary_ms:.2f} ms")
    print(f"One noisy copy:      {noisy_ms:.2f} ms ({noisy_ms / ordinary_ms:.1f}x)")
    print("This is a stand-in layer, not a real language model.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # show a friendly message, never a silent close
        print(f"\nSomething went wrong: {error}")
    finally:
        # Keeps the window open when the .exe is double-clicked.
        input("\nPress Enter to close.")
