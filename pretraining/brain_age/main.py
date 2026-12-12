import os
import argparse
import yaml
import monai
import torch
import wandb
import pandas as pd
import numpy as np
import nibabel as nib
import re
from sklearn.model_selection import train_test_split

from monai.config import print_config
from monai.networks.nets import SwinUNETR

from transforms import *
from plot_age_distribution import *
from load_data import *
from loss import *
from train import *
from testfunction import *
from testfunction import test

import matplotlib.pyplot as plt

print_config()

# Set the PYTORCH_CUDA_ALLOC_CONF to avoid memory fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Set CUDA launch blocking to help with debugging
torch.backends.cudnn.benchmark = True
os.environ["TORCH_USE_CUDA_DSA"] = "1"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main(cfg):
    """
    Main function to initialize the model, load data, and run training and testing phases.
    """

    # Specify the name of the directory to save models and logs
    directory_name = cfg["run"]["directory_name"]
    os.makedirs(directory_name, exist_ok=True)

    # Initialize your model
    model = SwinUNETR(
        in_channels=int(cfg["model"]["in_channels"]),
        out_channels=int(cfg["model"]["out_channels"]),
        use_checkpoint=bool(cfg["model"]["use_checkpoint"]),
    )

    # Use DataParallel if multiple GPUs are available
    model = torch.nn.DataParallel(model).to(device)

    # Initialize optimizer and scheduler
    lr = float(cfg["optimizer"]["lr"])
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=float(cfg["optimizer"]["weight_decay"])
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=int(cfg["scheduler"]["step_size"]),
        gamma=float(cfg["scheduler"]["gamma"])
    )

    max_epochs = int(cfg["run"]["max_epochs"])

    # Load the last model weights (if available)
    model, optimizer, scheduler, start_epoch, last_val_loss, best_val_loss = load_last_model(
        model, optimizer, scheduler, directory_name
    )

    # Call the load_data function to create datasets and dataloaders
    ds_train, train_loader, ds_val, val_loader, ds_test, test_loader = load_data(
        directory_name,
        cfg["data"]["matched_csv_path"]
    )

    # Start training
    train(
        train_loader,
        val_loader,
        model,
        optimizer,
        scheduler,
        max_epochs,
        directory_name,
        start_epoch=start_epoch
    )

    # Test the trained model
    test_csv_path = os.path.join(directory_name, "test_set.csv")
    test(test_loader, model, directory_name, test_csv_path)

    print("Training and testing complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    # # Set up Weights & Biases
    # if wandb.run is None:
    #     wandb.init(
    #         project=cfg["wandb"]["project"],
    #         name=cfg["wandb"]["run_name"]
    #     )

    # Auto-fill: if wandb.project is null, set it to directory_name
    if cfg.get("wandb", {}).get("project", None) in (None, "null"):
        cfg["wandb"]["project"] = cfg["run"]["directory_name"]



    # W&B init
    wb = cfg.get("wandb", {}) or {}
    if wb.get("enabled", True):
        if wandb.run is None:
            wandb.init(
                project=wb["project"],
                name=wb.get("run_name", None),
                mode=wb.get("mode", "offline"),
                config=cfg,  # logs full config
                settings=wandb.Settings(start_method="offline" if wb.get("mode", "offline") == "offline" else "thread"),
            )
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        print("CUDA is not available. Using CPU.")

    main(cfg)