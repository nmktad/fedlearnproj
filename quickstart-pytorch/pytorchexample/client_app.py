"""ClientApp for local FashionMNIST training and evaluation."""

from __future__ import annotations

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from pytorchexample.data import load_client_data
from pytorchexample.model import CustomFashionModel


app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Train the model on this client's local data."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(context.run_config["seed"]))

    model = CustomFashionModel()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    initial_state_dict = {
        key: value.detach().clone() for key, value in model.state_dict().items()
    }
    model.to(device)

    partition_id = int(context.node_config["partition-id"])
    data_dir = str(context.run_config["data-dir"])
    batch_size = int(msg.content["config"]["batch-size"])
    local_epochs = int(msg.content["config"]["local-epochs"])
    learning_rate = float(msg.content["config"]["lr"])
    client_optimizer = str(context.run_config["client-optimizer"])
    client_algorithm = str(context.run_config["client-algorithm"])
    malicious_ratio = float(context.run_config["malicious-ratio"])
    attack_type = str(context.run_config["attack-type"])
    model_poison_scale = float(context.run_config["model-poison-scale"])
    num_clients = int(context.run_config["num-clients"])
    num_malicious = int(num_clients * malicious_ratio)
    is_malicious = partition_id < num_malicious
    poison_labels = is_malicious and attack_type == "data"

    train_loader, _ = load_client_data(partition_id, data_dir, batch_size)

    criterion = torch.nn.CrossEntropyLoss()

    # Choose the local optimizer from the run configuration.
    if client_optimizer == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    elif client_optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    else:
        raise ValueError(f"Unknown client optimizer: {client_optimizer}")

    train_loss = 0.0
    train_acc = 0.0

    # FedAvg trains for local epochs; FedSGD performs one mini-batch step.
    if client_algorithm == "fedavg":
        for _ in range(local_epochs):
            train_loss, train_acc = model.train_epoch(
                train_loader,
                criterion,
                optimizer,
                device,
                poison_labels=poison_labels,
            )
    elif client_algorithm == "fedsgd":
        train_loss, train_acc = model.train_one_step(
            train_loader,
            criterion,
            optimizer,
            device,
            poison_labels=poison_labels,
        )
    else:
        raise ValueError(f"Unknown client algorithm: {client_algorithm}")

    if is_malicious and attack_type == "model":
        poisoned_state_dict = {}
        for key, value in model.state_dict().items():
            update = value.detach().cpu() - initial_state_dict[key].cpu()
            poisoned_state_dict[key] = initial_state_dict[key].cpu() + model_poison_scale * update
        model.load_state_dict(poisoned_state_dict)
    elif attack_type not in {"none", "data", "model"}:
        raise ValueError(f"Unknown attack type: {attack_type}")

    metrics = {
        "train_loss": train_loss,
        "train_acc": train_acc,
        "num-examples": len(train_loader.dataset),
        "is_malicious": float(is_malicious),
    }

    content = RecordDict(
        {
            "arrays": ArrayRecord(model.state_dict()),
            "metrics": MetricRecord(metrics),
        }
    )

    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Evaluate the model on this client's validation data."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(context.run_config["seed"]))

    model = CustomFashionModel()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    model.to(device)

    partition_id = int(context.node_config["partition-id"])
    data_dir = str(context.run_config["data-dir"])
    batch_size = int(context.run_config["batch-size"])

    _, val_loader = load_client_data(partition_id, data_dir, batch_size)

    criterion = torch.nn.CrossEntropyLoss()
    eval_loss, eval_acc = model.test_epoch(val_loader, criterion, device)

    metrics = {
        "eval_loss": eval_loss,
        "eval_acc": eval_acc,
        "num-examples": len(val_loader.dataset),
    }

    content = RecordDict({"metrics": MetricRecord(metrics)})

    return Message(content=content, reply_to=msg)
