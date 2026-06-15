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
    fedprox_mu = float(run_config["fedprox-mu"])
    batch_size = int(run_config["batch-size"])
    seed = int(run_config["seed"])
    client_algorithm = str(run_config["client-algorithm"])

    torch.manual_seed(seed)
    global_rng = random.Random(seed)

    global_model = CustomFashionModel()
    global_state_dict = global_model.state_dict()
    global_control_variate = {
        name: torch.zeros_like(param)
        for name, param in global_model.named_parameters()
    }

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
                "fedprox-mu": fedprox_mu,
            }
        )

        train_messages = []
        for node_id in train_node_ids:
            train_content = {
                "arrays": ArrayRecord(global_state_dict),
                "config": train_config,
            }
            if client_algorithm == "scaffold":
                train_content["control-variate"] = ArrayRecord(global_control_variate)

            train_messages.append(
                Message(
                    content=RecordDict(train_content),
                    message_type="train",
                    dst_node_id=node_id,
                    group_id=str(server_round),
                )
            )

        train_replies = list(grid.send_and_receive(train_messages))

        client_state_dicts = []
        train_metrics = []
        train_num_examples = []

        for reply in train_replies:
            if not reply.has_content():
                raise RuntimeError("A training client failed and returned no content.")
            client_state_dicts.append(reply.content["arrays"].to_torch_state_dict())
            metrics = dict(reply.content["metrics"])
            train_metrics.append(metrics)
            train_num_examples.append(int(metrics["num-examples"]))

        global_state_dict = fedavg(client_state_dicts, train_num_examples)
        aggregated_train_metrics = aggregate_metrics(train_metrics, train_num_examples)

        if client_algorithm == "scaffold":
            client_control_variates = [
                reply.content["control-variate"].to_torch_state_dict()
                for reply in train_replies
            ]
            total_clients = len(node_ids)
            num_sampled = len(train_node_ids)
            for key in global_control_variate:
                mean_control_delta = torch.stack(
                    [
                        client_control_variate[key] - global_control_variate[key]
                        for client_control_variate in client_control_variates
                    ]
                ).mean(dim=0)
                global_control_variate[key] = (
                    global_control_variate[key]
                    + (num_sampled / total_clients) * mean_control_delta
                )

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
            if not reply.has_content():
                raise RuntimeError("An evaluation client failed and returned no content.")
            metrics = dict(reply.content["metrics"])
            eval_metrics.append(metrics)
            eval_num_examples.append(int(metrics["num-examples"]))

        aggregated_eval_metrics = aggregate_metrics(eval_metrics, eval_num_examples)

        round_result = {
            "round": server_round,
            "num_train_clients": len(train_node_ids),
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

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    results_file = results_dir / f"{context.run_id}.json"
    results_file.write_text(json.dumps(results, indent=2))
    print(f"Saved results to {results_file}")
