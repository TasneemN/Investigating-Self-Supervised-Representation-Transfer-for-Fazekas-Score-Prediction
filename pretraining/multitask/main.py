import os
import argparse
import yaml
import torch
import wandb
import numpy as np
os.environ.setdefault("TORCH_HOME", os.path.expanduser("~/.cache/torch")) # Set the cache directory for pretrained models(Alexnet weights for the perceptualloss)
from monai.config import print_config
from torch.backends import cudnn

from testfunction import test
from swinunetr import *   # shared encoder + 2 heads
from train import multitask_train
from load_data import load_multitask_dataloaders_groupwise

print_config()

# -------------------------------------------------
# Environment / perf setup
# -------------------------------------------------
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TORCH_USE_CUDA_DSA"] = "1"
cudnn.benchmark = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main(cfg):
    """
    Multitask main:
      - builds the shared SwinUNETR multitask model
      - builds a unified multitask dataloader (inpainting + age in same batch)
      - runs multitask_train()
      - runs test()
    """

    # -------------------------
    # output / checkpoint dir
    # -------------------------
    directory_name = cfg["run"]["directory_name"]
    os.makedirs(directory_name, exist_ok=True)

    # -------------------------
    # model
    # -------------------------
    multitask_model = SwinUNETR(
        in_channels=int(cfg["model"]["in_channels"]),
        out_channels_recon=int(cfg["model"]["out_channels_recon"]),
        out_channels_age=int(cfg["model"]["out_channels_age"]),
        use_checkpoint=bool(cfg["model"]["use_checkpoint"]),
        spatial_dims=int(cfg["model"]["spatial_dims"]),
    )

    # DataParallel
    multitask_model = torch.nn.DataParallel(multitask_model).to(device)

    # -------------------------
    # optimizer / scheduler
    # -------------------------
    lr = float(cfg["optimizer"]["lr"])
    optimizer = torch.optim.Adam(
        multitask_model.parameters(),
        lr=lr,
        weight_decay=float(cfg["optimizer"]["weight_decay"]),
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=int(cfg["scheduler"]["step_size"]),
        gamma=float(cfg["scheduler"]["gamma"]),
    )

    max_epochs = int(cfg["run"]["max_epochs"])

    # -------------------------
    # dataloaders
    # -------------------------
    dsets = load_multitask_dataloaders_groupwise(
        Full_Data=cfg["data"]["full_data"],
        output_dir=directory_name,
    )

    train_loader = dsets["multitask"]["train_loader"]
    val_loader   = dsets["multitask"]["val_loader"]
    test_loader  = dsets["multitask"]["test_loader"]

    # -------------------------
    # train multitask
    # -------------------------
    multitask_train(
        model=multitask_model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        max_epochs=max_epochs,
        directory_name=directory_name,
        lambda_inpaint=float(cfg["training"]["lambda_inpaint"]),
        lambda_age=float(cfg["training"]["lambda_age"]),
        steps_per_epoch=cfg["training"].get("steps_per_epoch", None),
        start_epoch=int(cfg["training"].get("start_epoch", 1)),

    )

    print("Training complete.")

    # -------------------------
    # test multitask
    # -------------------------
    test_csv = os.path.join(directory_name, "test_set.csv")

    test(
        test_loader=test_loader,
        model=multitask_model,
        directory_name=directory_name,
        test_csv=test_csv,
    )

    print("Multitask training script finished.")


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