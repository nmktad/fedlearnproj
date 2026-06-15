"""ServerApp for manual FedAvg orchestration."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, RecordDict
from flwr.serverapp import Grid, ServerApp

from pytorchexample.model import CustomFashionModel


def sample_clients(
    node_ids: List[int],
    fraction: float,
    global_rng: random.Random,
) -> List[int]:
    """Sample a fraction of available clients."""
    sample_size = max(1, int(len(node_ids) * fraction))
    sample_size = min(sample_size, len(node_ids))
    return global_rng.sample(node_ids, sample_size)


def fedavg(
    state_dicts: List[Dict[str, torch.Tensor]],
    num_examples: List[int],
) -> Dict[str, torch.Tensor]:
    """Aggregate client model weights using FedAvg."""
    total_examples = sum(num_examples)
    aggregated_state_dict = {}

    for key in state_dicts[0].keys():
        # Weight each client's model by its number of local examples.
        weighted_sum = sum(
            state_dict[key] * (num_examples[i] / total_examples)
            for i, state_dict in enumerate(state_dicts)
        )
        aggregated_state_dict[key] = weighted_sum

    return aggregated_state_dict


def fedmedian(state_dicts: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Aggregate client model weights using coordinate-wise median."""
    aggregated_state_dict = {}

    for key in state_dicts[0].keys():
        stacked = torch.stack([state_dict[key] for state_dict in state_dicts])
        aggregated_state_dict[key] = torch.median(stacked, dim=0).values

    return aggregated_state_dict


def krum(
    state_dicts: List[Dict[str, torch.Tensor]],
    num_malicious: int,
) -> Dict[str, torch.Tensor]:
    """Select the client update closest to the majority using Krum."""
    num_updates = len(state_dicts)
    closest_count = max(1, min(num_updates - 1, num_updates - num_malicious - 2))
    flattened_updates = [
        torch.cat([tensor.detach().cpu().flatten() for tensor in state_dict.values()])
        for state_dict in state_dicts
    ]

    scores = []
    for idx, update in enumerate(flattened_updates):
        distances = [
            torch.norm(update - other_update).item()
            for other_idx, other_update in enumerate(flattened_updates)
            if other_idx != idx
        ]
        scores.append(sum(sorted(distances)[:closest_count]))

    selected_idx = min(range(num_updates), key=lambda idx: scores[idx])
    return state_dicts[selected_idx]


def aggregate_models(
    strategy: str,
    state_dicts: List[Dict[str, torch.Tensor]],
    num_examples: List[int],
    num_malicious: int,
) -> Dict[str, torch.Tensor]:
    """Dispatch to the configured aggregation strategy."""
    if strategy == "fedavg":
        return fedavg(state_dicts, num_examples)
    if strategy == "fedmedian":
        return fedmedian(state_dicts)
    if strategy == "krum":
        return krum(state_dicts, num_malicious)

    raise ValueError(f"Unknown strategy: {strategy}")


def aggregate_metrics(
    metrics: List[Dict[str, float]],
    num_examples: List[int],
) -> Dict[str, float]:
    """Aggregate client metrics using weighted average."""
    total_examples = sum(num_examples)
    aggregated_metrics = {}

    for key in metrics[0].keys():
        if key == "num-examples":
            continue

        aggregated_metrics[key] = sum(
            client_metrics[key] * (num_examples[i] / total_examples)
            for i, client_metrics in enumerate(metrics)
        )

    return aggregated_metrics


app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Run manual FedAvg training and evaluation rounds."""
    run_config = context.run_config
    num_rounds = int(run_config["num-server-rounds"])
    fraction_train = float(run_config["fraction-train"])
    fraction_evaluate = float(run_config["fraction-evaluate"])
    local_epochs = int(run_config["local-epochs"])
    learning_rate = float(run_config["learning-rate"])
    batch_size = int(run_config["batch-size"])
    seed = int(run_config["seed"])
    strategy = str(run_config["strategy"])
    malicious_ratio = float(run_config["malicious-ratio"])
    krum_f = int(run_config["krum-f"])
    output_dir = str(run_config["output-dir"])
    experiment_name = str(run_config["experiment-name"])

    torch.manual_seed(seed)
    global_rng = random.Random(seed)

    global_model = CustomFashionModel()
    global_state_dict = global_model.state_dict()

    results = []
    node_ids = list(grid.get_node_ids())

    for server_round in range(1, num_rounds + 1):
        # Send the current global model to the sampled training clients.
        train_node_ids = sample_clients(node_ids, fraction_train, global_rng)
        train_config = ConfigRecord(
            {
                "lr": learning_rate,
                "local-epochs": local_epochs,
                "batch-size": batch_size,
            }
        )

        train_messages = [
            Message(
                content=RecordDict(
                    {
                        "arrays": ArrayRecord(global_state_dict),
                        "config": train_config,
                    }
                ),
                message_type="train",
                dst_node_id=node_id,
                group_id=str(server_round),
            )
            for node_id in train_node_ids
        ]

        train_replies = list(grid.send_and_receive(train_messages))

        client_state_dicts = []
        train_metrics = []
        train_num_examples = []

        for reply in train_replies:
            client_state_dicts.append(reply.content["arrays"].to_torch_state_dict())
            metrics = dict(reply.content["metrics"])
            train_metrics.append(metrics)
            train_num_examples.append(int(metrics["num-examples"]))

        suspected_malicious = krum_f
        if suspected_malicious < 0:
            suspected_malicious = int(len(train_node_ids) * malicious_ratio)
        global_state_dict = aggregate_models(
            strategy,
            client_state_dicts,
            train_num_examples,
            suspected_malicious,
        )
        aggregated_train_metrics = aggregate_metrics(train_metrics, train_num_examples)

        # Evaluate the updated global model on sampled validation clients.
        eval_node_ids = sample_clients(node_ids, fraction_evaluate, global_rng)
        eval_messages = [
            Message(
                content=RecordDict({"arrays": ArrayRecord(global_state_dict)}),
                message_type="evaluate",
                dst_node_id=node_id,
                group_id=str(server_round),
            )
            for node_id in eval_node_ids
        ]

        eval_replies = list(grid.send_and_receive(eval_messages))
        eval_metrics = []
        eval_num_examples = []

        for reply in eval_replies:
            metrics = dict(reply.content["metrics"])
            eval_metrics.append(metrics)
            eval_num_examples.append(int(metrics["num-examples"]))

        aggregated_eval_metrics = aggregate_metrics(eval_metrics, eval_num_examples)

        round_result = {
            "round": server_round,
            "strategy": strategy,
            "num_train_clients": len(train_node_ids),
            "malicious_ratio": malicious_ratio,
            "attack_type": str(run_config["attack-type"]),
            "malicious_train_fraction": aggregated_train_metrics.get("is_malicious"),
            "train_loss": aggregated_train_metrics.get("train_loss"),
            "train_acc": aggregated_train_metrics.get("train_acc"),
            "fed_eval_loss": aggregated_eval_metrics.get("eval_loss"),
            "fed_eval_acc": aggregated_eval_metrics.get("eval_acc"),
        }
        results.append(round_result)
        print(
            f"Round {server_round}: "
            f"train_loss={round_result['train_loss']:.4f}, "
            f"train_acc={round_result['train_acc']:.4f}, "
            f"eval_loss={round_result['fed_eval_loss']:.4f}, "
            f"eval_acc={round_result['fed_eval_acc']:.4f}"
        )

    results_dir = Path(output_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    results_name = experiment_name if experiment_name else str(context.run_id)
    results_file = results_dir / f"{results_name}.json"
    results_file.write_text(json.dumps(results, indent=2))
    print(f"Saved results to {results_file}")
