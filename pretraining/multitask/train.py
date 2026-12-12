import os
import torch
import numpy as np
import wandb
from swinunetr import *
from loss import (
    inpainting_loss,
    inpainting_metrics,
    voxel_mae_loss,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_next_batch(loader, iters_dict, name):
    """
    Safely get the next batch from a loader, and restart the iterator if exhausted.
    """
    if name not in iters_dict:
        iters_dict[name] = iter(loader)
    try:
        batch = next(iters_dict[name])
    except StopIteration:
        iters_dict[name] = iter(loader)
        batch = next(iters_dict[name])
    return batch
def get_core(m):
    return m.module if hasattr(m, "module") else m


def multitask_train(
    model,
    train_loader, 
    val_loader,
    optimizer,
    scheduler,
    max_epochs,
    directory_name,
    lambda_inpaint=100.0,
    lambda_age=1.0,
    steps_per_epoch=None,
    start_epoch=1,
):
    """
    Joint training loop for:
      - Inpainting / reconstruction head      (forward_inpaint)
      - Voxel-level brain age regression head (forward_age)

    Arguments:
        model: MultiTaskSwinUNETR with forward_inpaint() and forward_age()
        train_loader: DataLoader for multitask training
        val_loader:   DataLoader for validation
        optimizer: torch optimizer
        scheduler: LR scheduler
        max_epochs: total number of epochs
        directory_name: where to save checkpoints
        lambda_inpaint: weight for inpainting loss
        lambda_age:     weight for age loss
        steps_per_epoch: number of multitask steps per epoch.
                         If None, we default to min(len(loader_inpaint), len(loader_age))
        start_epoch: epoch to start from (for resume)
    """

    os.makedirs(directory_name, exist_ok=True)

    model = model.to(device)


    # Track best validation combined loss for checkpointing
    best_val_loss_total = float("inf")
    best_model_path = os.path.join(directory_name, "best_model.pt")
    last_model_path = os.path.join(directory_name, "last_model.pt")

    # ---- Resume (prefer last, fallback to best) ----
    resume_ckpt = None
    if os.path.exists(os.path.join(directory_name, "last_model.pt")):
        #resume_ckpt = torch.load(os.path.join(directory_name, "last_model.pt"), map_location=device)
        resume_ckpt = torch.load(
            os.path.join(directory_name, "last_model.pt"),
            map_location=device,
            weights_only=False,
        )
    elif os.path.exists(os.path.join(directory_name, "best_model.pt")):
        resume_ckpt = torch.load(os.path.join(directory_name, "best_model.pt"), map_location=device)

    if resume_ckpt is not None:
        core = get_core(model)
        core.load_state_dict(resume_ckpt["state_dict"])
        # restore optimizer/scheduler if present (present in "last_model.pt")
        if "optimizer" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer"])
        if "scheduler" in resume_ckpt:
            scheduler.load_state_dict(resume_ckpt["scheduler"])
        best_val_loss_total = float(resume_ckpt.get("best_val_loss_total", float("inf")))
        # <-- IMPORTANT: bump start_epoch based on ckpt
        start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
        print(f"[Resume] epoch -> {start_epoch}, best_val_loss_total={best_val_loss_total}")




    # steps_per_epoch default
    if steps_per_epoch is None:
        steps_per_epoch = len(train_loader)

    for epoch in range(start_epoch, max_epochs + 1):
        print(f"\nEpoch {epoch}")
        model.train()
        core = get_core(model)


        running_train_total   = 0.0
        running_train_inpaint = 0.0
        running_train_age     = 0.0

        # persistent dataloader iters
        iters = {}

        # -------------------------
        # TRAIN LOOP
        # -------------------------
        for step in range(steps_per_epoch):
            # ---- pull batches from each task ----
            batch = get_next_batch(train_loader, iters, "multitask")

            mask = batch["mask"].to(device).float()
            age_loss_mask = batch["age_loss_mask"].to(device).float()

            # 2-channel inpainting input/target
            img_inp = torch.cat([batch["t1w_inp"], batch["t2f_inp"]], dim=1).to(device)
            gt_inp  = torch.cat([batch["t1w_gt"],  batch["t2f_gt"] ], dim=1).to(device)

            # 2-channel age input: same corrupted input used for reconstruction 
            
            img_age = img_inp  # use the same input for both tasks (could also experiment with clean img_age)
            gt_age  = (batch["age"] if "age" in batch else batch["nonnoisyage"]).to(device)

            optimizer.zero_grad(set_to_none=True)


            pred_recon = core.forward_recon(img_inp).float()
            pred_age   = core.forward_age(img_age).float()

            #loss_inp = inpainting_loss(pred_recon, gt_inp, mask)
            loss_inp = 0.5 * (
            inpainting_loss(pred_recon[:, 0:1], gt_inp[:, 0:1], mask) +
            inpainting_loss(pred_recon[:, 1:2], gt_inp[:, 1:2], mask)
            )

            loss_age = voxel_mae_loss(pred_age, gt_age, age_loss_mask)

            total_loss = lambda_inpaint * loss_inp + lambda_age * loss_age
            total_loss.backward()
            optimizer.step()


            running_train_total   += float(total_loss.item())
            running_train_inpaint += float(loss_inp.item())
            running_train_age     += float(loss_age.item())

            # log LR each step
            wandb.log({"lr": optimizer.param_groups[0]["lr"]})

            # little progress bar
            print("=", end="", flush=True)

        # ---- average train loss over the epoch ----
        train_loss_total   = running_train_total   / steps_per_epoch
        train_loss_inpaint = running_train_inpaint / steps_per_epoch
        train_loss_age     = running_train_age     / steps_per_epoch

        print(
            f"\n[Epoch {epoch}] "
            f"train_total={train_loss_total:.4f} "
            f"train_inpaint={train_loss_inpaint:.4f} "
            f"train_age={train_loss_age:.4f}"
        )

        # -------------------------
        # VALIDATION LOOP
        # -------------------------
        model.eval()

        core = get_core(model)


        val_inpaint_losses, val_age_losses, val_ssim_scores, val_psnr_scores = [], [], [], []

        with torch.no_grad():
            for b in val_loader:
                mask = b["mask"].to(device).float()
                age_loss_mask = b["age_loss_mask"].to(device).float()
                img_inp = torch.cat([b["t1w_inp"], b["t2f_inp"]], dim=1).to(device)
                gt_inp  = torch.cat([b["t1w_gt"],  b["t2f_gt"] ], dim=1).to(device)

                img_age = img_inp  # use the same input for both tasks (could also experiment with clean img_age)
                gt_age  = (b["nonnoisyage"] if "nonnoisyage" in b else b["age"]).to(device)

                pred_recon = core.forward_recon(img_inp).float()
                pred_age   = core.forward_age(img_age).float()

                
                v_loss_inp = 0.5 * (
                inpainting_loss(pred_recon[:, 0:1], gt_inp[:, 0:1], mask) +
                inpainting_loss(pred_recon[:, 1:2], gt_inp[:, 1:2], mask)
                )

                v_loss_age = voxel_mae_loss(pred_age, gt_age, age_loss_mask)

                val_inpaint_losses.append(float(v_loss_inp.item()))
                val_age_losses.append(float(v_loss_age.item()))

                mets0 = inpainting_metrics(pred_recon[:, 0:1], gt_inp[:, 0:1], mask)
                mets1 = inpainting_metrics(pred_recon[:, 1:2], gt_inp[:, 1:2], mask)

                val_ssim_scores.append(0.5 * (mets0["ssim"] + mets1["ssim"]))
                val_psnr_scores.append(0.5 * (mets0["psnr"] + mets1["psnr"]))



        # ---- aggregate validation stats ----
        mean_val_inpaint = np.mean(val_inpaint_losses) if len(val_inpaint_losses) > 0 else 0.0
        mean_val_age     = np.mean(val_age_losses)     if len(val_age_losses) > 0 else 0.0
        mean_val_total   = lambda_inpaint * mean_val_inpaint + lambda_age * mean_val_age

        if len(val_ssim_scores) > 0:
            # mean_val_ssim = torch.stack(val_ssim_scores).mean().item()
            # mean_val_psnr = torch.stack(val_psnr_scores).mean().item()
            mean_val_ssim = torch.cat(
                [score.reshape(-1) for score in val_ssim_scores],
                dim=0
            ).mean().item()

            mean_val_psnr = torch.cat(
                [score.reshape(-1) for score in val_psnr_scores],
                dim=0
            ).mean().item()
        else:
            mean_val_ssim = 0.0
            mean_val_psnr = 0.0

        print(
            f"[Epoch {epoch}] "
            f"val_total={mean_val_total:.4f} "
            f"val_inpaint={mean_val_inpaint:.4f} "
            f"val_age={mean_val_age:.4f} "
            f"val_ssim={mean_val_ssim:.4f} "
            f"val_psnr={mean_val_psnr:.4f} | "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )

        # log epoch metrics to wandb
        wandb.log({
            "train_total": train_loss_total,
            "train_inpaint": train_loss_inpaint,
            "train_age": train_loss_age,
            "val_total": mean_val_total,
            "val_inpaint": mean_val_inpaint,
            "val_age": mean_val_age,
            "val_ssim": mean_val_ssim,
            "val_psnr": mean_val_psnr,
            "lr": optimizer.param_groups[0]["lr"],
        })

        # -------------------------
        # CHECKPOINTING
        # -------------------------
        # best model based on combined val loss
        if mean_val_total < best_val_loss_total:
            print("Saving BEST multitask model ✅")
            best_val_loss_total = mean_val_total
            torch.save({
                "epoch": epoch,
                "state_dict": core.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_val_loss_total": best_val_loss_total,
                "val_inpaint": mean_val_inpaint,
                "val_age": mean_val_age,
            }, best_model_path)

        # always save last
        print("Saving LAST multitask model")
        torch.save({
            "epoch": epoch,
            "state_dict": core.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val_loss_total": best_val_loss_total,
            "val_inpaint": mean_val_inpaint,
            "val_age": mean_val_age,
        }, last_model_path)

        # Scheduler step and free VRAM
        scheduler.step()
        torch.cuda.empty_cache()
    print("Training complete.")
