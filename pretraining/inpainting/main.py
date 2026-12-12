import os
os.environ.setdefault("TORCH_HOME", os.path.expanduser("~/.cache/torch"))  # Set the cache directory for pretrained model for the perceptual loss

import argparse
import yaml
import torch
import wandb
import monai
import numpy as np
import pandas as pd
import nibabel as nib
import re
import matplotlib.pyplot as plt

from monai.config import print_config
from monai.networks.nets import SwinUNETR
from monai.metrics import SSIMMetric

from transforms import *
from load_data import *
from loss import *
from train import train
from testfunction import test

print_config()

# Set environment variables
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TORCH_USE_CUDA_DSA"] = "1"
torch.backends.cudnn.benchmark = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main(cfg):
    """
    Main function to initialize the model, load data, and run training and testing phases.
    """

    # === Paths and dirs ===
    directory_name = cfg["run"]["directory_name"]
    output_dir = cfg["run"].get("output_dir", directory_name)
    os.makedirs(directory_name, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    full_data = cfg["data"]["full_data"]

    # === Model: 2-channel in, 2-channel out (T1 + FLAIR) ===
    model = SwinUNETR(
        in_channels=int(cfg["model"]["in_channels"]),
        out_channels=int(cfg["model"]["out_channels"]),
        use_checkpoint=bool(cfg["model"]["use_checkpoint"]),
    )
    model = torch.nn.DataParallel(model).to(device)

    # === Optimizer & Scheduler ===
    lr = float(cfg["optimizer"]["lr"])
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=float(cfg["optimizer"]["weight_decay"]),
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=int(cfg["scheduler"]["step_size"]),
        gamma=float(cfg["scheduler"]["gamma"]),
    )

    max_epochs = int(cfg["run"]["max_epochs"])

    # === Load datasets & loaders ===
    ds_train, train_loader, ds_val, val_loader, ds_test, test_loader = load_data(
        output_dir=output_dir,
        csv_path=full_data,
    )

    train_csv = os.path.join(output_dir, "train_set.csv")
    test_csv = os.path.join(output_dir, "test_set.csv")

    # === Training ===
    train(
        train_loader=train_loader,
        train_csv=train_csv,
        val_loader=val_loader,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        max_epochs=max_epochs,
        directory_name=directory_name,
        start_epoch=int(cfg["training"].get("start_epoch", 1)),
    )

    # === Testing ===
    test(
        test_loader=test_loader,
        model=model,
        directory_name=directory_name,
        test_csv=test_csv,
    )

    print("Training and testing complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    if wandb.run is None:
        wandb.init(
            project=cfg["wandb"]["project"],
            name=cfg["wandb"]["run_name"],
            mode=cfg["wandb"].get("mode", "offline"),
        )

    print(f"Using device: {device}")
    main(cfg)