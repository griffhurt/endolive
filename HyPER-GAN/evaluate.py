"""
pip install torchmetrics lpips
python evaluate.py \
--ckpt <checkpoint> \
--rendered ../constructs/datasets/cadaveric_training_data_cropped_512 \
--enhanced ../constructs/datasets/cadaveric_translated_constructs_run1_7 \
--real ../constructs/datasets/live_training_data_512
"""

import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from main import UNetGenerator, PairedDataset, RealDataset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt",      type=str, required=True)
    p.add_argument("--rendered",  type=str, required=True)
    p.add_argument("--enhanced",  type=str, required=True)
    p.add_argument("--real",      type=str, required=True)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--device",    type=str, default="cuda")
    p.add_argument("--max_images", type=int, default=None,
                   help="Cap per-dataset sample count (None = all). Useful for smoke-testing.")
    return p.parse_args()


def to_uint8(x):
    """[-1, 1] float NCHW to [0, 255] uint8 NCHW (for FID/KID)."""
    return ((x + 1.0) * 127.5).clamp(0, 255).to(torch.uint8)


def to_01(x):
    """[-1, 1] float NCHW to [0, 1] float NCHW (for PSNR/SSIM)."""
    return ((x + 1.0) / 2.0).clamp(0, 1)


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device(args.device)

    # Import metrics
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.kid import KernelInceptionDistance
    from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
    import lpips

    # Load model
    print(f"Loading checkpoint: {args.ckpt}")
    G = UNetGenerator().to(device).eval()
    G.load_state_dict(torch.load(args.ckpt, map_location=device))

    # Load data
    paired = PairedDataset(args.rendered, args.enhanced)
    real   = RealDataset(args.real)
    paired_loader = DataLoader(paired, batch_size=args.batch_size, shuffle=False,
                               num_workers=args.num_workers, pin_memory=True)
    real_loader   = DataLoader(real,   batch_size=args.batch_size, shuffle=False,
                               num_workers=args.num_workers, pin_memory=True)

    # Metrics
    fid   = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    # KID subset_size must be <= number of samples on each side
    kid_subset = min(1000, len(real), len(paired))
    kid_source = KernelInceptionDistance(subset_size=kid_subset, normalize=False).to(device)  # rendered (source) vs real (target) — baseline gap
    kid = KernelInceptionDistance(subset_size=kid_subset, normalize=False).to(device)  # fake (student) vs real (target) — headline
    kid_teacher = KernelInceptionDistance(subset_size=kid_subset, normalize=False).to(device)  # enhanced (teacher) vs real (target) — reference
    kid_paired = KernelInceptionDistance(subset_size=kid_subset, normalize=False).to(device)  # fake (student) vs enhanced (teacher) — distillation
    psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    lpips_vals = []

    # Pass 1: real images into FID/KID (real side
    n_real = 0
    for img in tqdm(real_loader, desc="Real to FID/KID"):
        if args.max_images is not None and n_real >= args.max_images:
            break
        img = img.to(device, non_blocking=True)
        u8 = to_uint8(img)
        fid.update(u8, real=True)
        kid.update(u8, real=True)
        kid_source.update(u8, real=True)
        kid_teacher.update(u8, real=True)
        n_real += u8.shape[0]

    # Pass 2: rendered to fake; feed FID/KID (fake side) and paired metrics vs enhanced
    n_fake = 0
    for x, y in tqdm(paired_loader, desc="Rendered to fake (FID/KID + paired)"):
        if args.max_images is not None and n_fake >= args.max_images:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        fake = G(x)

        # Distribution metrics
        u8_fake = to_uint8(fake)
        u8_y = to_uint8(y)
        u8_x = to_uint8(x)
        fid.update(u8_fake, real=False)
        kid.update(u8_fake, real=False)
        # KID: source (rendered) vs target — pre-translation baseline
        kid_source.update(u8_x, real=False)
        # KID: teacher vs target — translation-quality reference
        kid_teacher.update(u8_y, real=False)
        # KID: student vs teacher — distillation
        kid_paired.update(u8_fake, real=False)
        kid_paired.update(u8_y,    real=True)

        # Perceptual paired metric: LPIPS wants [-1, 1]
        d = lpips_fn(fake, y).view(-1)
        lpips_vals.append(d)

        # PSNR / SSIM: [0, 1]
        f01, y01 = to_01(fake), to_01(y)
        psnr.update(f01, y01)
        ssim.update(f01, y01)

        n_fake += fake.shape[0]

    # Print report
    fid_val = fid.compute().item()
    kid_s_mean, kid_s_std = [t.item() for t in kid_source.compute()]
    kid_mean, kid_std   = [t.item() for t in kid.compute()]
    kid_t_mean, kid_t_std = [t.item() for t in kid_teacher.compute()]
    kid_p_mean, kid_p_std = [t.item() for t in kid_paired.compute()]
    psnr_val = psnr.compute().item()
    ssim_val = ssim.compute().item()
    lpips_val = torch.cat(lpips_vals).mean().item()

    student_gap_closed = 100.0 * (kid_s_mean - kid_mean) / kid_s_mean if kid_s_mean > 0 else float("nan")
    teacher_gap_closed = 100.0 * (kid_s_mean - kid_t_mean) / kid_s_mean if kid_s_mean > 0 else float("nan")

    print("\n=== Results ===")
    print(f"n_real={n_real}   n_fake={n_fake}")
    print(f"FID   (fake     vs real):      {fid_val:8.3f}       (lower = better)")
    print( "--- Cadaveric to Live KID (x1e-3, lower = better) ---")
    print(f"KID   (rendered vs real):      {kid_s_mean*1e3:8.3f} ± {kid_s_std*1e3:.3f}   pre-translation baseline (gap to close)")
    print(f"KID   (enhanced vs real):      {kid_t_mean*1e3:8.3f} ± {kid_t_std*1e3:.3f}   teacher's translation (reference)")
    print(f"KID   (fake     vs real):      {kid_mean*1e3:8.3f} ± {kid_std*1e3:.3f}   student's translation (HEADLINE)")
    print(f"  teacher closed {teacher_gap_closed:5.1f}% of the gap")
    print(f"  student closed {student_gap_closed:5.1f}% of the gap")
    print( "--- Distillation diagnostics ---")
    print(f"KID   (fake     vs enhanced):  {kid_p_mean*1e3:8.3f} ± {kid_p_std*1e3:.3f}   student to teacher distribution match")
    print(f"LPIPS (fake     vs enhanced):  {lpips_val:8.4f}       per-sample perceptual distance to teacher")
    print(f"PSNR  (fake     vs enhanced):  {psnr_val:8.3f} dB    pixel fidelity to teacher")
    print(f"SSIM  (fake vs enhanced):  {ssim_val:8.4f}       (higher = better)")


if __name__ == "__main__":
    main()
