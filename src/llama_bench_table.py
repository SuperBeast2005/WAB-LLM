"""Erstellt eine Tabelle der llama-bench-Geschwindigkeit über Run-0 bis Run-2."""

import json
import math
import statistics
import warnings
from pathlib import Path

import matplotlib.pyplot as plt

if __package__:
    from .evaluate import (
        canonical_model_name,
        relative_dispersion_percent,
    )
else:
    from evaluate import (
        canonical_model_name,
        relative_dispersion_percent,
    )


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "bench-data"
OUTPUT_PATH = ROOT_DIR / "bilder" / "Llama-Bench-Run-0-bis-2.png"

RUN_IDS = range(3)
MODEL_ORDER = (
    "Qwen3.5-2B-Q4_K_M",
    "Qwen3.5-2B",
    "Qwen3.5-9B Q4_K_M",
)
SPEED_MODES = ("PP", "TG")


def collect_measurements(
    data_dir: Path = DATA_DIR,
) -> dict[str, dict[str, list[float]]]:
    """Liest PP- und TG-Tokens/s aus allen llama-bench-Dateien der drei Runs."""
    measurements = {
        model_name: {mode: [] for mode in SPEED_MODES}
        for model_name in MODEL_ORDER
    }

    for run_id in RUN_IDS:
        run_dir = data_dir / f"Run-{run_id}"
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run-Ordner fehlt: '{run_dir}'.")

        bench_files = list(run_dir.rglob("llama-bench.json"))
        if not bench_files:
            raise FileNotFoundError(
                f"Keine llama-bench.json-Dateien in '{run_dir}' gefunden."
            )

        for bench_file in bench_files:
            model_name = canonical_model_name(bench_file.parent.name)
            if model_name not in measurements:
                raise ValueError(
                    f"Unbekannter Modellordner '{bench_file.parent.name}' "
                    f"in '{bench_file}'."
                )

            raw_json = bench_file.read_bytes()
            if not raw_json.strip():
                warnings.warn(
                    f"Leere llama-bench-Datei wird ausgelassen: "
                    f"'{bench_file}'.",
                    stacklevel=2,
                )
                continue
            encoding = (
                "utf-16"
                if raw_json.startswith((b"\xff\xfe", b"\xfe\xff"))
                else "utf-8-sig"
            )
            try:
                records = json.loads(raw_json.decode(encoding))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"Ungültige llama-bench-JSON-Datei '{bench_file}': "
                    f"{error}."
                ) from error
            if not isinstance(records, list):
                raise ValueError(
                    f"Erwartete eine JSON-Liste in '{bench_file}'."
                )

            for record in records:
                if not isinstance(record, dict):
                    raise ValueError(
                        f"Ungültiger llama-bench-Eintrag in '{bench_file}'."
                    )

                n_prompt = record.get("n_prompt")
                n_gen = record.get("n_gen")
                if (
                    isinstance(n_prompt, int)
                    and n_prompt > 0
                    and n_gen == 0
                ):
                    mode = "PP"
                elif (
                    n_prompt == 0
                    and isinstance(n_gen, int)
                    and n_gen > 0
                ):
                    mode = "TG"
                else:
                    raise ValueError(
                        f"Eintrag ohne eindeutigen PP-/TG-Modus in "
                        f"'{bench_file}': n_prompt={n_prompt!r}, "
                        f"n_gen={n_gen!r}."
                    )

                avg_tps = record.get("avg_ts")
                if (
                    isinstance(avg_tps, bool)
                    or not isinstance(avg_tps, (int, float))
                    or not math.isfinite(avg_tps)
                ):
                    raise ValueError(
                        f"Ungültiger avg_ts-Wert in '{bench_file}': "
                        f"{avg_tps!r}."
                    )
                measurements[model_name][mode].append(float(avg_tps))

    for model_name, model_measurements in measurements.items():
        for mode, values in model_measurements.items():
            if len(values) < 2:
                raise ValueError(
                    f"Für {model_name} {mode} wurden weniger als zwei "
                    "Messwerte gefunden; die Standardabweichung ist nicht "
                    "berechenbar."
                )

    return measurements


def create_table() -> Path:
    measurements = collect_measurements()
    column_labels = [
        "Modell",
        "PP Mittelwert ± Stdabw.\n(Tokens/s)",
        "PP rel. Streuung",
        "TG Mittelwert ± Stdabw.\n(Tokens/s)",
        "TG rel. Streuung",
    ]

    table_rows = []
    for model_name in MODEL_ORDER:
        row = [model_name]
        for mode in SPEED_MODES:
            values = measurements[model_name][mode]
            mean = statistics.mean(values)
            deviation = statistics.stdev(values)
            row.append(f"{mean:.2f} ± {deviation:.2f} (n={len(values)})")
            row.append(
                f"{relative_dispersion_percent(mean, deviation):.2f}%"
            )
        table_rows.append(row)

    figure, axis = plt.subplots(figsize=(11.5, 3.0))
    axis.axis("off")
    table = axis.table(
        cellText=table_rows,
        colLabels=column_labels,
        cellLoc="center",
        colLoc="center",
        colWidths=[0.20, 0.25, 0.15, 0.25, 0.15],
        bbox=[0.05, 0.30, 0.90, 0.48],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)

    for (row_index, column_index), cell in table.get_celld().items():
        cell.PAD = 0.08
        if row_index == 0:
            cell.set_height(cell.get_height() * 1.3)
            cell.set_facecolor("#D9E2F3")
            cell.set_text_props(weight="bold")
        elif row_index % 2 == 0:
            cell.set_facecolor("#F2F2F2")

    figure.suptitle(
        "llama-bench: Geschwindigkeit über Run-0 bis Run-2",
        fontsize=14,
        y=0.94,
    )
    figure.text(
        0.5,
        0.12,
        "Je Modell alle vorhandenen Benchmark-Dateien zusammengefasst; "
        "Stichproben-Standardabweichung über die Messwerte.",
        ha="center",
        fontsize=9,
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return OUTPUT_PATH


if __name__ == "__main__":
    print(f"Tabelle gespeichert: {create_table()}")
