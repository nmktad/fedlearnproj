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
    model.to(device)
    global_params = {
        name: param.detach().clone().to(device)
        for name, param in model.named_parameters()
    }

    partition_id = int(context.node_config["partition-id"])
    data_dir = str(context.run_config["data-dir"])
    batch_size = int(msg.content["config"]["batch-size"])
    local_epochs = int(msg.content["config"]["local-epochs"])
    learning_rate = float(msg.content["config"]["lr"])
    fedprox_mu = float(msg.content["config"]["fedprox-mu"])
    client_optimizer = str(context.run_config["client-optimizer"])
    client_algorithm = str(context.run_config["client-algorithm"])

    scaffold_global_control_variate = None
    scaffold_local_control_variate = None
    updated_local_control_variate = None
    if client_algorithm == "scaffold":
        scaffold_global_control_variate = {
            name: tensor.to(device)
            for name, tensor in msg.content["control-variate"].to_torch_state_dict().items()
        }
        if "control-variate" in context.state:
            scaffold_local_control_variate = {
                name: tensor.to(device)
                for name, tensor in context.state[
                    "control-variate"
                ].to_torch_state_dict().items()
            }
        else:
            scaffold_local_control_variate = {
                name: torch.zeros_like(param)
                for name, param in global_params.items()
            }

    train_loader, _ = load_client_data(partition_id, data_dir, batch_size)

    criterion = torch.nn.CrossEntropyLoss()

    # Choose the local optimizer from the run configuration.
    if client_optimizer == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    elif client_optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    else:
        raise ValueError(f"Unknown client optimizer: {client_optimizer}")

    train_loss = 0.0
    train_acc = 0.0

    # FedAvg and FedProx train for local epochs; FedSGD performs one mini-batch step.
    if client_algorithm == "fedavg":
        for _ in range(local_epochs):
            train_loss, train_acc = model.train_epoch(
                train_loader,
                criterion,
                optimizer,
                device,
            )
    elif client_algorithm == "fedprox":
        for _ in range(local_epochs):
            train_loss, train_acc = model.train_epoch(
                train_loader,
                criterion,
                optimizer,
                device,
                global_params=global_params,
                fedprox_mu=fedprox_mu,
            )
    elif client_algorithm == "scaffold":
        for _ in range(local_epochs):
            train_loss, train_acc = model.train_epoch(
                train_loader,
                criterion,
                optimizer,
                device,
                scaffold_local_control_variate=scaffold_local_control_variate,
                scaffold_global_control_variate=scaffold_global_control_variate,
            )

        total_steps = local_epochs * len(train_loader)
        updated_local_control_variate = {}
        for name, param in model.named_parameters():
            updated_local_control_variate[name] = (
                scaffold_local_control_variate[name]
                - scaffold_global_control_variate[name]
                + (global_params[name].to(device) - param.detach())
                / (learning_rate * total_steps)
            ).cpu()

        context.state["control-variate"] = ArrayRecord(updated_local_control_variate)
    elif client_algorithm == "fedsgd":
        train_loss, train_acc = model.train_one_step(
            train_loader,
            criterion,
            optimizer,
            device,
        )
    else:
        raise ValueError(f"Unknown client algorithm: {client_algorithm}")

    metrics = {
        "train_loss": train_loss,
        "train_acc": train_acc,
        "num-examples": len(train_loader.dataset),
    }

    content = RecordDict(
        {
            "arrays": ArrayRecord(model.state_dict()),
            "metrics": MetricRecord(metrics),
        }
    )
    if client_algorithm == "scaffold":
        content["control-variate"] = ArrayRecord(updated_local_control_variate)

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
