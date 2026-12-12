import os
import numpy as np
import pandas as pd
import torch
import nibabel as nib
import wandb

from monai.inferers import SlidingWindowInferer
from loss import inpainting_loss, inpainting_metrics, voxel_mae_loss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_core(m):
    return m.module if hasattr(m, "module") else m


def test(test_loader, model, directory_name, test_csv):
    """
    Multitask test:
      - Inpainting (T1w + T2f reconstruction)
      - Voxel-level brain age prediction

    Assumes batch contains:
        t1w_inp, t2f_inp, t1w_gt, t2f_gt,
        age or nonnoisyage, mask, age_loss_mask (optional, if different from mask)
    """

    device = next(model.parameters()).device

    # ---------------------------
    # Output directories
    # ---------------------------
    inpaint_dir = os.path.join(directory_name, "test_results_inpainting")
    age_dir     = os.path.join(directory_name, "test_results_age")
    os.makedirs(inpaint_dir, exist_ok=True)
    os.makedirs(age_dir, exist_ok=True)

    # ---------------------------
    # Load best model
    # ---------------------------
    best_model_path = os.path.join(directory_name, "best_model.pt")
    if os.path.exists(best_model_path):
        ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
        core = get_core(model)
        core.load_state_dict(ckpt["state_dict"])
        print("✅ Best model loaded for testing.")
    else:
        print("⚠️ Best model not found, using current weights.")

    model.eval()
    core = get_core(model)

    # ---------------------------
    # Load test CSV
    # ---------------------------
    test_df = pd.read_csv(test_csv)
    if "imgs" not in test_df.columns:
        raise ValueError("test_csv must contain column 'imgs'")

    # ---------------------------
    # Sliding window inferer
    # ---------------------------
    inferer = SlidingWindowInferer(
        roi_size=(192, 192, 192),
        sw_batch_size=3,
        overlap=0.5,
        mode="gaussian",
        device=device,
    )

    # ---------------------------
    # Metrics containers
    # ---------------------------
    inpaint_losses, inpaint_psnr, inpaint_ssim = [], [], []
    age_losses, test_losses = [], []

    # =================================================
    # TEST LOOP
    # =================================================
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):

            if batch_idx >= len(test_df):
                continue

            mask = batch["mask"].to(device).float()
            age_loss_mask = batch["age_loss_mask"].to(device).float()

            img_path = test_df.iloc[batch_idx]["imgs"]
            base = os.path.basename(img_path).replace(".nii.gz", "")

            # =================================================
            # Inpainting head
            # =================================================
            img_inp = torch.cat(
                [batch["t1w_inp"], batch["t2f_inp"]], dim=1
            ).to(device)

            gt_inp = torch.cat(
                [batch["t1w_gt"], batch["t2f_gt"]], dim=1
            ).to(device)

            pred = inferer(img_inp, core.forward_recon).float()

            loss_inp = 0.5 * (
                inpainting_loss(pred[:, 0:1], gt_inp[:, 0:1], mask) +
                inpainting_loss(pred[:, 1:2], gt_inp[:, 1:2], mask)
            )

            mets0 = inpainting_metrics(pred[:, 0:1], gt_inp[:, 0:1], mask)
            mets1 = inpainting_metrics(pred[:, 1:2], gt_inp[:, 1:2], mask)

            ssim = 0.5 * (mets0["ssim"] + mets1["ssim"])
            psnr = 0.5 * (mets0["psnr"] + mets1["psnr"])

            inpaint_losses.append(loss_inp.item())
            inpaint_ssim.append(ssim.item())
            inpaint_psnr.append(psnr.item())

            wandb.log({
                "test_inpaint/loss_batch": loss_inp.item(),
                "test_inpaint/ssim_batch": ssim.item(),
                "test_inpaint/psnr_batch": psnr.item(),
            })

            pred_masked = pred * mask

            nib.save(
                nib.Nifti1Image(pred_masked[:, 0].cpu().numpy().squeeze(), np.eye(4)),
                os.path.join(inpaint_dir, base + "_t1w.nii.gz"),
            )
            nib.save(
                nib.Nifti1Image(pred_masked[:, 1].cpu().numpy().squeeze(), np.eye(4)),
                os.path.join(inpaint_dir, base + "_t2f.nii.gz"),
            )

            # =================================================
            # Age head
            # =================================================
            gt_age = (
                batch["nonnoisyage"]
                if "nonnoisyage" in batch
                else batch["age"]
            ).to(device)

            img_age = img_inp

            pred_age = inferer(img_age, core.forward_age).float() * age_loss_mask

            loss_age = voxel_mae_loss(pred_age, gt_age, age_loss_mask)

            age_losses.append(loss_age.item())
            test_losses.append(loss_age.item())

            wandb.log({"test_age/voxel_mae_batch": loss_age.item()})

            nib.save(
                nib.Nifti1Image(pred_age.cpu().numpy().squeeze(), np.eye(4)),
                os.path.join(age_dir, base + "_age.nii.gz"),
            )

    # =================================================
    # FINAL METRICS
    # =================================================
    if len(inpaint_losses) > 0:
        wandb.log({
            "test_inpaint/loss_mean": np.mean(inpaint_losses),
            "test_inpaint/loss_std":  np.std(inpaint_losses),
            "test_inpaint/ssim_mean": np.mean(inpaint_ssim),
            "test_inpaint/psnr_mean": np.mean(inpaint_psnr),
        })

        print(f"[Inpainting] Loss: {np.mean(inpaint_losses):.4f}")

    if len(age_losses) > 0:
        wandb.log({
            "test_age/voxel_mae_mean": np.mean(age_losses),
            "test_age/voxel_mae_std":  np.std(test_losses),
        })

        print(f"[Age] Voxel MAE: {np.mean(age_losses):.4f}")

    print("✅ Multitask testing complete.")
