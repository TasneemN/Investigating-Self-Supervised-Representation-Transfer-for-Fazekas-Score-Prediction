import torch
from monai.losses import PerceptualLoss
from monai.metrics import SSIMMetric, PSNRMetric

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------
# Perceptual loss module for inpainting
# -----------------------
perceptual_loss_fn = PerceptualLoss(
    spatial_dims=3,
    network_type="alex",      # alexnet-style feature extractor
    pretrained=True,          # use pretrained feature extractor if available
    is_fake_3d=True,          # 2.5D perceptual features for 3D
).to(device)

# freeze params so perceptual model isn't updated by backprop
perceptual_loss_fn.eval()
for p in perceptual_loss_fn.parameters():
    p.requires_grad = False

# -----------------------
# Metrics (logging only; no gradients)
# -----------------------
ssim_metric = SSIMMetric(
    spatial_dims=3,
    win_size=11,
    data_range=1.0,
    kernel_type="gaussian",
    kernel_sigma=1.5,
    k1=0.01,
    k2=0.03,
    reduction="mean",
)

psnr_metric = PSNRMetric(
    max_val=1.0,
    reduction="mean",
    get_not_nans=False,
)

# def inpainting_loss(pred_img, target_img):
#     """
#     pred_img:    (B, C, D, H, W) predicted reconstruction
#     target_img:  (B, C, D, H, W) ground truth clean image
#     returns: scalar perceptual loss tensor (requires_grad=True)
#     """
#     pred_img = pred_img.to(device)
#     target_img = target_img.to(device)
#     loss = perceptual_loss_fn(pred_img, target_img)
#     return loss
def inpainting_loss(pred_img, target_img, mask):
    """
    Compute perceptual loss only inside mask (brain region).
    pred_img, target_img: (B, 1, D, H, W)  # single modality (T1w or T2F)
    mask: (B, 1, D, H, W)

    mask should be float {0,1}
    """
    mask = mask.to(device).float()
    pred_img   = (pred_img.to(device)   * mask)
    target_img = (target_img.to(device) * mask)

    loss = perceptual_loss_fn(pred_img, target_img)
    return loss


def inpainting_metrics(pred_img, target_img, mask):
    """
    Compute SSIM & PSNR only inside mask (brain region).
    pred_img, target_img, mask are torch tensors with shape (B, 1, D, H, W)
    """
    with torch.no_grad():
        mask = mask.to(device).float()
        pred_img   = pred_img.to(device)   * mask
        target_img = target_img.to(device) * mask

        ssim_val = ssim_metric(y_pred=pred_img, y=target_img)
        psnr_val = psnr_metric(y_pred=pred_img, y=target_img)

    return {
        "ssim": ssim_val.detach().cpu(),
        "psnr": psnr_val.detach().cpu(),
    }

def voxel_mae_loss(pred_age, ground_truth_age, age_loss_mask):
    """
    Mean Absolute Error over masked voxels only.

    Args:
        pred_age          (B, 1, D, H, W)
        ground_truth_age  (B, 1, D, H, W)
        age_loss_mask     (B, 1, D, H, W)  binary brain mask

    Returns:
        scalar torch.Tensor (requires_grad=True)
    """
    voxel_losses = []
    mask = age_loss_mask.to(device).float()


    B = ground_truth_age.shape[0]
    for i in range(B):
        gt_i = ground_truth_age[i]
        pr_i = pred_age[i]
        m_i  = age_loss_mask[i]

        # skip samples where GT is totally empty (edge case from your code)
        if torch.sum(gt_i) <= 0:
            continue

        # masked prediction and target
        masked_pred = pr_i * m_i
        masked_gt   = gt_i * m_i

        denom = torch.sum(m_i)
        if denom > 0:
            # per-sample MAE over mask
            loss_img = torch.sum(torch.abs(masked_pred - masked_gt)) / denom
            voxel_losses.append(loss_img)

    if len(voxel_losses) == 0:
        # no valid samples -> return a zero loss on correct device
        return torch.tensor(0.0, device=pred_age.device, requires_grad=True)

    voxel_losses = torch.stack(voxel_losses, dim=0)  # (valid_samples,)
    loss = voxel_losses.mean()                      # scalar
    return loss

