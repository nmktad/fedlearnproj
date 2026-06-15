from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
from prettytable import PrettyTable


class ResultsVisualizer:
    """
    Multi-run analyzer:
    - Each run has a name/label (e.g., "alpha=0.1", "alpha=1.0")
    - Each run points to one JSON file produced by the server
    """

    def __init__(self) -> None:
        self.runs: Dict[str, List[dict]] = {}

    def add_run(self, name: str, file_name: str) -> None:
        """Load a JSON results file and register it under name."""
        with open(file_name, "r", encoding="utf-8") as f:
            self.runs[name] = json.load(f)

    def print_run_summary_table(self) -> None:
        """Print a summary table using the final round of each run."""
        table = PrettyTable()
        table.field_names = [
            "Run",
            "Final train_loss",
            "Final train_acc",
            "Final eval_loss",
            "Final eval_acc",
        ]

        for name, rounds in self.runs.items():
            final_round = rounds[-1]
            table.add_row(
                [
                    name,
                    self._format_metric(final_round.get("train_loss")),
                    self._format_metric(final_round.get("train_acc")),
                    self._format_metric(final_round.get("fed_eval_loss")),
                    self._format_metric(final_round.get("fed_eval_acc")),
                ]
            )

        print(table)

    def plot_metric(self, metric: str, fig_directory: str) -> None:
        """Plot one metric against round for all loaded runs."""
        fig_path = Path(fig_directory)
        fig_path.mkdir(parents=True, exist_ok=True)

        plt.figure()

        for name, rounds in self.runs.items():
            x_values = [round_data["round"] for round_data in rounds]
            y_values = [round_data[metric] for round_data in rounds]
            plt.plot(x_values, y_values, marker="o", label=name)

        plt.xlabel("Round")
        plt.ylabel(metric)
        plt.title(metric)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(fig_path / f"{metric}.png")
        plt.close()

    def plot_all(self, fig_directory: str) -> None:
        """Plot the standard metrics produced by the server."""
        for metric in ["train_loss", "train_acc", "fed_eval_loss", "fed_eval_acc"]:
            self.plot_metric(metric, fig_directory)

    def _format_metric(self, value: object) -> str:
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)


def compare_fedavg_fedprox(results_dir: Path) -> None:
    alphas = ["100", "1", "0_01"]
    metrics = ["train_loss", "train_acc", "fed_eval_loss", "fed_eval_acc"]
    fedavg_dir = results_dir / "fedavg" if (results_dir / "fedavg").exists() else results_dir
    fedprox_dir = results_dir / "fedprox"
    figures_dir = results_dir / "fedavg_vs_fedprox"

    for alpha in alphas:
        fedavg_file = fedavg_dir / f"alpha_{alpha}.json"
        fedprox_file = fedprox_dir / f"alpha_{alpha}.json"

        visualizer = ResultsVisualizer()
        alpha_label = alpha.replace("_", ".")
        visualizer.add_run(f"FedAvg alpha={alpha_label}", str(fedavg_file))
        visualizer.add_run(f"FedProx alpha={alpha_label}", str(fedprox_file))

        alpha_figures_dir = figures_dir / f"alpha_{alpha}"
        for metric in metrics:
            visualizer.plot_metric(metric, str(alpha_figures_dir))

    print(f"Saved FedAvg vs FedProx figures to {figures_dir}")


def compare_all_algorithms(results_dir: Path) -> None:
    alphas = ["100", "1", "0_01"]
    metrics = ["train_loss", "train_acc", "fed_eval_loss", "fed_eval_acc"]
    algorithms = {
        "FedAvg": results_dir / "fedavg",
        "FedProx": results_dir / "fedprox",
        "SCAFFOLD": results_dir / "scaffold",
    }
    figures_dir = results_dir / "all_algorithms"

    for alpha in alphas:
        visualizer = ResultsVisualizer()
        alpha_label = alpha.replace("_", ".")

        for algorithm, algorithm_dir in algorithms.items():
            visualizer.add_run(
                f"{algorithm} alpha={alpha_label}",
                str(algorithm_dir / f"alpha_{alpha}.json"),
            )

        visualizer.print_run_summary_table()
        alpha_figures_dir = figures_dir / f"alpha_{alpha}"
        for metric in metrics:
            visualizer.plot_metric(metric, str(alpha_figures_dir))

    print(f"Saved all-algorithm comparison figures to {figures_dir}")


def plot_results_directory(results_dir: Path) -> None:
    visualizer = ResultsVisualizer()
    result_files = sorted(results_dir.glob("**/*.json"))

    if not result_files:
        print(f"No result files found in {results_dir}.")
        return

    for file_path in result_files:
        visualizer.add_run(file_path.stem, str(file_path))

    visualizer.print_run_summary_table()
    fig_directory = str(results_dir / "figures")
    visualizer.plot_all(fig_directory)
    print(f"Saved figures to {fig_directory}")


def main() -> None:
    results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")

    if len(sys.argv) > 2 and sys.argv[2] == "fedavg-vs-fedprox":
        compare_fedavg_fedprox(results_dir)
        return

    if len(sys.argv) > 2 and sys.argv[2] == "all-algorithms":
        compare_all_algorithms(results_dir)
        return

    plot_results_directory(results_dir)


if __name__ == "__main__":
    main()
