import os
import numpy as np
import pandas as pd
import torch
import nibabel as nib
import wandb
from monai.inferers import SlidingWindowInferer

from loss import (
    perceptual_inpainting_loss_function,
    compute_bimodal_metrics,
    device,
)
from load_data import *


def test(test_loader, model, directory_name, test_csv):
    """
    Evaluate the trained model on a test dataset and save predictions.

    Assumes:
        - batch["img"]         : masked bimodal input  (B, 2, D, H, W)   [0=T1, 1=FLAIR]
        - batch["groundtruth"] : clean bimodal target  (B, 2, D, H, W)
        - batch["mask"]        : binary mask (B, 1 or 2, D, H, W)
        - test_csv has columns: 'imgs' (T1 path), 'flair' (FLAIR path)
    """
    model.to(device)
    model.eval()

    results_dir = os.path.join(directory_name, "test_results")
    os.makedirs(results_dir, exist_ok=True)

    # Load best model
    best_model_path = os.path.join(directory_name, "best_model.pt")
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        print("Best model loaded for testing.")
    else:
        print("Best model not found. Using current model.")

    # CSV
    test_df = pd.read_csv(test_csv)

    # Sliding window inferer
    window_size = (192, 192, 192)
    overlap = 0.5
    inferer = SlidingWindowInferer(
        roi_size=window_size,
        sw_batch_size=3,
        overlap=overlap,
        mode="gaussian",
        device=device,
    )

    total_loss = 0.0
    total_batches = 0
    epoch_psnr_scores = []
    epoch_ssim_scores = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            img, groundtruth, mask = safe_load(batch)
            if img is None:
                continue

            # Paths for T1 and FLAIR
            img_path = test_df.iloc[batch_idx]["imgs"]   # T1
            flair_path = test_df.iloc[batch_idx]["flair"]  # FLAIR
            base_name = os.path.basename(img_path).replace(".nii.gz", "")

            try:
                img = img.to(device)
                groundtruth = groundtruth.to(device)

                # Inference
                pred_img = inferer(img, model)  # (B, 2, D, H, W)

                # Loss
                loss = perceptual_inpainting_loss_function(pred_img, groundtruth)

                # Metrics
                metrics = compute_bimodal_metrics(pred_img, groundtruth)
                epoch_psnr_scores.append(metrics["psnr_mean"])
                epoch_ssim_scores.append(metrics["ssim_mean"])

                total_loss += loss.item()
                total_batches += 1

                wandb.log({"Test Loss": loss.item()})

                # ---------- Save predictions for BOTH modalities ----------
                # Extract for first sample in batch
                # Channel 0 = T1, channel 1 = FLAIR
                pred_t1_np    = pred_img[0, 0].cpu().numpy()
                pred_flair_np = pred_img[0, 1].cpu().numpy()

                img_t1_np     = img[0, 0].cpu().numpy()
                img_flair_np  = img[0, 1].cpu().numpy()

                gt_t1_np      = groundtruth[0, 0].cpu().numpy()
                gt_flair_np   = groundtruth[0, 1].cpu().numpy()

                # Load affines (if your FLAIR is registered to T1, you *could* reuse T1 affine for all)
                affine_t1 = nib.load(img_path).affine
                try:
                    affine_flair = nib.load(flair_path).affine
                except Exception:
                    # Fallback: use T1 affine for FLAIR too
                    affine_flair = affine_t1

                # ---- T1 files ----
                save_img_t1_path = os.path.join(
                    results_dir, f"{base_name}_test_img_T1.nii.gz"
                )
                save_pred_t1_path = os.path.join(
                    results_dir, f"{base_name}_test_pred_T1.nii.gz"
                )
                save_gt_t1_path = os.path.join(
                    results_dir, f"{base_name}_test_gt_T1.nii.gz"
                )

                nib.save(nib.Nifti1Image(img_t1_np, affine_t1),  save_img_t1_path)
                nib.save(nib.Nifti1Image(pred_t1_np, affine_t1), save_pred_t1_path)
                nib.save(nib.Nifti1Image(gt_t1_np, affine_t1),   save_gt_t1_path)

                # ---- FLAIR files ----
                save_img_flair_path = os.path.join(
                    results_dir, f"{base_name}_test_img_FLAIR.nii.gz"
                )
                save_pred_flair_path = os.path.join(
                    results_dir, f"{base_name}_test_pred_FLAIR.nii.gz"
                )
                save_gt_flair_path = os.path.join(
                    results_dir, f"{base_name}_test_gt_FLAIR.nii.gz"
                )

                nib.save(nib.Nifti1Image(img_flair_np, affine_flair),  save_img_flair_path)
                nib.save(nib.Nifti1Image(pred_flair_np, affine_flair), save_pred_flair_path)
                nib.save(nib.Nifti1Image(gt_flair_np, affine_flair),   save_gt_flair_path)

                print(
                    f"Saved T1+FLAIR test volumes for {base_name}:\n"
                    f"  T1   -> {save_img_t1_path}, {save_gt_t1_path}, {save_pred_t1_path}\n"
                    f"  FLAIR-> {save_img_flair_path}, {save_gt_flair_path}, {save_pred_flair_path}"
                )

            except Exception as e:
                print(f"Error during prediction or saving result for batch {batch_idx}: {e}")

    # ----- Aggregate metrics -----
    if total_batches > 0:
        average_loss = total_loss / total_batches
        print(f"Average Test Loss: {average_loss}")
        wandb.log({"Average Test Loss": average_loss})
    else:
        print("No valid batches for testing.")
        average_loss = float("nan")

    avg_test_psnr = float(np.mean(epoch_psnr_scores)) if epoch_psnr_scores else 0.0
    avg_test_ssim = float(np.mean(epoch_ssim_scores)) if epoch_ssim_scores else 0.0

    wandb.log(
        {
            "test_psnr_mean": avg_test_psnr,
            "test_ssim_mean": avg_test_ssim,
        }
    )

    print(f"Test PSNR (mean): {avg_test_psnr:.4f}")
    print(f"Test SSIM (mean): {avg_test_ssim:.4f}")


def safe_load(batch):
    """
    Expects keys: "img", "groundtruth", "mask".
    """
    try:
        img = batch["img"].to(device)               # masked bimodal input
        groundtruth = batch["groundtruth"].to(device)  # clean bimodal target
        mask = batch["mask"].to(device)
        return img, groundtruth, mask
    except (EOFError, OSError, ValueError, KeyError) as e:
        meta = batch.get("img_meta_dict", {})
        fname = meta.get("filename_or_obj", "unknown_file")
        print(f"Skipping corrupted file {fname}: {e}")
        return None, None, None
