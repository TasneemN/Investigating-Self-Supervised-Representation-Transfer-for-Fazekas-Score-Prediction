import os
import torch
import pandas as pd
import nibabel as nib
import wandb
import numpy as np
from loss import (
    perceptual_inpainting_loss_function,
    compute_bimodal_metrics,
    device,   # from loss.py
)


def train(
    train_loader,
    train_csv,
    val_loader,
    model,
    optimizer,
    scheduler,
    max_epochs,
    directory_name,
    start_epoch: int = 1,
):
    """
    Training loop for bimodal inpainting (T1 + FLAIR).
    Uses perceptual loss for optimization and PSNR/SSIM as eval metrics.
    """

    model.to(device)

    # Load the training CSV (used only for saving debug patches)
    train_df = pd.read_csv(train_csv)

    # Paths for checkpoints & outputs
    checkpoint_path = os.path.join(directory_name, "best_model.pt")
    last_model_path = os.path.join(directory_name, "last_model.pt")
    training_results_dir = os.path.join(directory_name, "training")

    os.makedirs(directory_name, exist_ok=True)
    os.makedirs(training_results_dir, exist_ok=True)

    # Load checkpoint if exists
    best_val_loss = float("inf")
    if os.path.exists(last_model_path):
        checkpoint = torch.load(last_model_path, map_location=device)
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        start_epoch = checkpoint.get("epoch", 1) + 1
        print(f"Last model loaded. Resuming training from epoch {start_epoch}")

    # =======================
    #  TRAINING EPOCHS
    # =======================
    for epoch in range(start_epoch, max_epochs + 1):
        print(f"\n===== Epoch {epoch} =====")
        model.train()
        train_loss = 0.0

        epoch_train_psnr = []
        epoch_train_ssim = []

        # ------------- TRAIN LOOP -------------
        for batch_idx, batch in enumerate(train_loader):
            # Expect shapes (B, 2, D, H, W) for both
            img = batch["img"].to(device)            # masked input (T1 + FLAIR)
            groundtruth = batch["groundtruth"].to(device)  # clean target (T1 + FLAIR)
            mask = batch["mask"].to(device)          # not used in loss but kept if needed

            optimizer.zero_grad()

            # Forward
            pred_img = model(img).float()   # (B, 2, D, H, W)
            assert pred_img.requires_grad, "Predicted image does not require gradients!"

            # Perceptual loss (bimodal)
            loss = perceptual_inpainting_loss_function(pred_img, groundtruth)

            # Backprop
            loss.backward()
            optimizer.step()

            print("=", end="", flush=True)

            train_loss += loss.item()

            # Metrics (no grad)
            with torch.no_grad():
                metrics = compute_bimodal_metrics(pred_img, groundtruth)
                epoch_train_psnr.append(metrics["psnr_mean"])
                epoch_train_ssim.append(metrics["ssim_mean"])

            # Save debug patches every 200 batches
            if batch_idx % 200 == 0:
                try:
                    img_path = train_df.iloc[batch_idx]["imgs"]
                    save_filename = os.path.basename(img_path)
                    # Save T1 channel (channel 0)
                    img_t1_np  = img[0, 0].cpu().numpy()
                    gt_t1_np   = groundtruth[0, 0].cpu().numpy()
                    pred_t1_np = pred_img[0, 0].detach().cpu().numpy()

                    # Save FLAIR channel (channel 1)
                    img_fl_np  = img[0, 1].cpu().numpy()
                    gt_fl_np   = groundtruth[0, 1].cpu().numpy()
                    pred_fl_np = pred_img[0, 1].detach().cpu().numpy()

                    # --- T1 paths ---
                    save_img_t1_path = os.path.join(
                        training_results_dir,
                        f"{os.path.splitext(save_filename)[0]}_img_T1.nii.gz",
                    )
                    save_pred_t1_path = os.path.join(
                        training_results_dir,
                        f"{os.path.splitext(save_filename)[0]}_pred_T1.nii.gz",
                    )
                    save_gt_t1_path = os.path.join(
                        training_results_dir,
                        f"{os.path.splitext(save_filename)[0]}_gt_T1.nii.gz",
                    )

                    # --- FLAIR paths ---
                    save_img_fl_path = os.path.join(
                        training_results_dir,
                        f"{os.path.splitext(save_filename)[0]}_img_FLAIR.nii.gz",
                    )
                    save_pred_fl_path = os.path.join(
                        training_results_dir,
                        f"{os.path.splitext(save_filename)[0]}_pred_FLAIR.nii.gz",
                    )
                    save_gt_fl_path = os.path.join(
                        training_results_dir,
                        f"{os.path.splitext(save_filename)[0]}_gt_FLAIR.nii.gz",
                    )

                    affine = nib.load(img_path).affine

                    # Save T1
                    nib.save(nib.Nifti1Image(img_t1_np, affine), save_img_t1_path)
                    nib.save(nib.Nifti1Image(pred_t1_np, affine), save_pred_t1_path)
                    nib.save(nib.Nifti1Image(gt_t1_np, affine), save_gt_t1_path)

                    # Save FLAIR
                    nib.save(nib.Nifti1Image(img_fl_np, affine), save_img_fl_path)
                    nib.save(nib.Nifti1Image(pred_fl_np, affine), save_pred_fl_path)
                    nib.save(nib.Nifti1Image(gt_fl_np, affine), save_gt_fl_path)

                    print(
                        f"\nSaved training T1+FLAIR patches:\n"
                        f"  T1:    {save_img_t1_path}, {save_gt_t1_path}, {save_pred_t1_path}\n"
                        f"  FLAIR: {save_img_fl_path}, {save_gt_fl_path}, {save_pred_fl_path}"
                    )


           
                except Exception as e:
                    print(f"\nError saving training patch for batch {batch_idx}: {e}")

        # Epoch-level stats
        train_loss /= len(train_loader)
        avg_train_psnr = float(np.mean(epoch_train_psnr)) if epoch_train_psnr else 0.0
        avg_train_ssim = float(np.mean(epoch_train_ssim)) if epoch_train_ssim else 0.0

        print(
            f"\nEpoch {epoch} - Training Loss: {train_loss:.4f}, "
            f"PSNR (mean): {avg_train_psnr:.4f}, SSIM (mean): {avg_train_ssim:.4f}"
        )

        # ------------- VALIDATION LOOP -------------
        print(f"Starting Validation for Epoch {epoch}")
        model.eval()
        val_loss = 0.0
        epoch_val_psnr = []
        epoch_val_ssim = []

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                img = batch["img"].to(device)
                groundtruth = batch["groundtruth"].to(device)
                mask = batch["mask"].to(device)

                pred_img = model(img).float()

                current_val_loss = perceptual_inpainting_loss_function(
                    pred_img, groundtruth
                )
                val_loss += current_val_loss.item()

                metrics = compute_bimodal_metrics(pred_img, groundtruth)
                epoch_val_psnr.append(metrics["psnr_mean"])
                epoch_val_ssim.append(metrics["ssim_mean"])

                print(
                    f"Val Batch {batch_idx}: pred_img {pred_img.shape}, gt {groundtruth.shape}"
                )

                # Save debug val patches every 300 batches
                if batch_idx % 300 == 0:
                    try:
                        img_path = train_df.iloc[batch_idx]["imgs"]
                        save_filename = os.path.basename(img_path)
                        # T1
                        img_t1_np  = img[0, 0].cpu().numpy()
                        gt_t1_np   = groundtruth[0, 0].cpu().numpy()
                        pred_t1_np = pred_img[0, 0].detach().cpu().numpy()

                        # FLAIR
                        img_fl_np  = img[0, 1].cpu().numpy()
                        gt_fl_np   = groundtruth[0, 1].cpu().numpy()
                        pred_fl_np = pred_img[0, 1].detach().cpu().numpy()

                        # --- T1 paths ---
                        save_img_t1_path = os.path.join(
                            training_results_dir,
                            f"{os.path.splitext(save_filename)[0]}_img_T1.nii.gz",
                        )
                        save_pred_t1_path = os.path.join(
                            training_results_dir,
                            f"{os.path.splitext(save_filename)[0]}_pred_T1.nii.gz",
                        )
                        save_gt_t1_path = os.path.join(
                            training_results_dir,
                            f"{os.path.splitext(save_filename)[0]}_groundtruth_T1.nii.gz",
                        )

                        # --- FLAIR paths ---
                        save_img_fl_path = os.path.join(
                            training_results_dir,
                            f"{os.path.splitext(save_filename)[0]}_img_FLAIR.nii.gz",
                        )
                        save_pred_fl_path = os.path.join(
                            training_results_dir,
                            f"{os.path.splitext(save_filename)[0]}_pred_FLAIR.nii.gz",
                        )
                        save_gt_fl_path = os.path.join(
                            training_results_dir,
                            f"{os.path.splitext(save_filename)[0]}_groundtruth_FLAIR.nii.gz",
                        )

                        affine = nib.load(img_path).affine

                        # Save T1
                        nib.save(nib.Nifti1Image(img_t1_np, affine), save_img_t1_path)
                        nib.save(nib.Nifti1Image(pred_t1_np, affine), save_pred_t1_path)
                        nib.save(nib.Nifti1Image(gt_t1_np, affine), save_gt_t1_path)

                        # Save FLAIR
                        nib.save(nib.Nifti1Image(img_fl_np, affine), save_img_fl_path)
                        nib.save(nib.Nifti1Image(pred_fl_np, affine), save_pred_fl_path)
                        nib.save(nib.Nifti1Image(gt_fl_np, affine), save_gt_fl_path)

                        print(
                            f"Saved validation T1+FLAIR patches:\n"
                            f"  T1:    {save_img_t1_path}, {save_gt_t1_path}, {save_pred_t1_path}\n"
                            f"  FLAIR: {save_img_fl_path}, {save_gt_fl_path}, {save_pred_fl_path}"
                        )

                    except Exception as e:
                        print(f"Error saving validation patch for batch {batch_idx}: {e}")

        # Average validation loss & metrics
        val_loss /= len(val_loader)
        avg_val_psnr = float(np.mean(epoch_val_psnr)) if epoch_val_psnr else 0.0
        avg_val_ssim = float(np.mean(epoch_val_ssim)) if epoch_val_ssim else 0.0

        print(
            f"Epoch {epoch} - Validation Loss: {val_loss:.4f}, "
            f"PSNR (mean): {avg_val_psnr:.4f}, SSIM (mean): {avg_val_ssim:.4f}"
        )
        print(
            "Training epoch ",
            epoch,
            ", train loss:",
            train_loss,
            ", val loss:",
            val_loss,
            " | lr =",
            optimizer.param_groups[0]["lr"],
        )

        # ---------- wandb logging ----------
        wandb.log(
            {
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "train_psnr_mean": avg_train_psnr,
                "val_psnr_mean": avg_val_psnr,
                "train_ssim_mean": avg_train_ssim,
                "val_ssim_mean": avg_val_ssim,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )

        # ---------- Save best & last ----------
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "val_loss": val_loss,
                    "best_val_loss": best_val_loss,
                },
                checkpoint_path,
            )
            print("Best model saved.")

        torch.save(
            {
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "val_loss": val_loss,
                "best_val_loss": best_val_loss,
            },
            last_model_path,
        )

        # Step LR scheduler
        scheduler.step()

    print("Training complete.")
