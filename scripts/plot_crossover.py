from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def plot_csv(csv_path: Path, out_path: Path, title: str) -> None:
    if not csv_path.exists():
        print(f"Skip {csv_path}: not found")
        return
    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))

    for p, grp in df.groupby("depth_p"):
        grp = grp.sort_values("p_dephase")
        ax.errorbar(
            grp["p_dephase"],
            grp["qaoa_ratio_mean"],
            yerr=grp["qaoa_ratio_ci95"],
            marker="o",
            capsize=4,
            label=f"QAOA (p={p})",
        )

    greedy_line = df.groupby("p_dephase")["greedy_ratio_mean"].mean().sort_index()
    ax.plot(
        greedy_line.index,
        greedy_line.values,
        linestyle="--",
        color="black",
        label="Greedy baseline",
    )

    ax.set_title(title)
    ax.set_xlabel("Dephasing noise p_dephase")
    ax.set_ylabel("Approximation ratio (vs exact Max-Cut)")
    ax.set_ylim(0.0, 1.1)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    plot_csv(
        Path("crossover_summary.csv"),
        Path("crossover_plot_n5.png"),
        "Noisy QAOA vs Greedy (n=5)",
    )
    plot_csv(
        Path("crossover_summary_n6.csv"),
        Path("crossover_plot_n6.png"),
        "Noisy QAOA vs Greedy (n=6)",
    )