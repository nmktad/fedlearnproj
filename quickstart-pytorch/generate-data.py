# generate_data.py
from pathlib import Path
import tomli # Python 3.10+
from pytorchexample.data import generate_distributed_datasets

def main():
    # Read default hyperparameters from pyproject.toml
    cfg = tomli.loads(Path("pyproject.toml").read_text())["tool"]["flwr"]["app"]["config"]
    num_clients = int(cfg["num-clients"])
    alpha = float(cfg["alpha-dirichlet"])
    data_dir = str(cfg["data-dir"])
    generate_distributed_datasets(k=num_clients, alpha=alpha, save_dir=data_dir)

if __name__ == "__main__":
    main()
