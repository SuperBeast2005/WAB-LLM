"""Erstellt eine Grafik für HumanEval-Pass@1 und MMLU-Pro-Accuracy."""

from pathlib import Path

import matplotlib.pyplot as plt


ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT_DIR / "bilder" / "Pass@1-Accuracy-Beispiel.png"

BENCHMARKS = (
    "HumanEval (Pass@1)",
    "MMLU-Pro (Accuracy)",
)

# Benchmark-Scores in Prozent, gemäß den vom Nutzer bereitgestellten Werten.
MODEL_SCORES = {
    "Qwen3.5-2B-Q4_K_M": (34.2, 29),
    "Qwen3.5-2B-4bit": (36, 27),
    "Qwen3.5-9B-Q4_K_M": (70.1, 52),
    "Qwen3.5-9B-MLX-4bit": (89, 48.2),
}


def create_plot() -> Path:
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    benchmark_positions = (0, 0.8)
    model_styles = (
        ("#2878B5", "o"),
        ("#E07A2D", "s"),
        ("#3A923A", "^"),
        ("#9865B0", "D"),
    )
    model_offsets = (-0.24, -0.08, 0.08, 0.24)

    for (model_name, scores), (color, marker), offset in zip(
        MODEL_SCORES.items(),
        model_styles,
        model_offsets,
    ):
        if len(scores) != len(BENCHMARKS):
            raise ValueError(
                f"{model_name}: erwartet {len(BENCHMARKS)} Scores, "
                f"gefunden {len(scores)}."
            )

        point_positions = [
            position + offset for position in benchmark_positions
        ]
        axis.scatter(
            point_positions,
            scores,
            color=color,
            marker=marker,
            s=75,
            label=model_name,
            zorder=3,
        )
        for x_position, score in zip(point_positions, scores):
            axis.annotate(
                f"{score}%",
                (x_position, score),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=color,
            )

    axis.set_xticks(benchmark_positions, BENCHMARKS)
    axis.set_xlim(-0.35, 1.15)
    axis.set_ylim(0, 100)
    axis.set_yticks(range(0, 101, 10))
    axis.set_xlabel("Benchmark")
    axis.set_ylabel("Pass@1 / Accuracy (%)")
    axis.set_title("Benchmark-Scores der Qwen3.5-Modelle")
    axis.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
        loc="upper right",
        ncol=1,
    )
    figure.text(
        0.5,
        0.01,
        "Werte gemäß Nutzereingabe.",
        ha="center",
        fontsize=9,
        color="#666666",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return OUTPUT_PATH


if __name__ == "__main__":
    print(f"Grafik gespeichert: {create_plot()}")
