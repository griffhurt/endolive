"""
Translate a short sequence of consecutive cadaveric frames through a trained
CUT generator checkpoint and write the result as an MP4 (source | generated).
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from PIL import Image

# make repo imports work no matter where the script is invoked from
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.networks import define_G  # noqa: E402


def load_generator(
    ckpt_path: Path,
    ngf: int = 64,
    netG: str = "resnet_9blocks",
    norm: str = "instance",
    no_dropout: bool = True,
    device: str = "cuda",
) -> torch.nn.Module:
    opt_like = SimpleNamespace(
        input_nc=3,
        output_nc=3,
        ngf=ngf,
        netG=netG,
        normG=norm,
        no_dropout=no_dropout,
        no_antialias=False,
        no_antialias_up=False,
        init_type="xavier",
        init_gain=0.02,
    )
    net = define_G(
        input_nc=3,
        output_nc=3,
        ngf=ngf,
        netG=netG,
        norm=norm,
        use_dropout=not no_dropout,
        init_type="xavier",
        init_gain=0.02,
        no_antialias=False,
        no_antialias_up=False,
        gpu_ids=[],
        opt=opt_like,
    )
    state = torch.load(ckpt_path, map_location="cpu")
    state = {k.replace("module.", "", 1): v for k, v in state.items()}
    net.load_state_dict(state)
    net.eval()
    net.to(device)
    return net


def to_tensor(img: Image.Image, size: int) -> torch.Tensor:
    img = img.resize((size, size), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(img)).float() / 255.0
    x = x.permute(2, 0, 1).unsqueeze(0)
    x = (x - 0.5) / 0.5
    return x


def to_uint8(x: torch.Tensor) -> np.ndarray:
    x = (x.clamp(-1, 1) + 1.0) / 2.0
    return (x[0].permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)


def label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.putText(
        out, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
    )
    cv2.putText(
        out, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1, cv2.LINE_AA,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epoch", default="latest", help="'latest' or an epoch number")
    ap.add_argument("--checkpoints-dir", default="./checkpoints")
    ap.add_argument("--name", default="constructs_run1")
    ap.add_argument("--src-dir", default="./datasets/cadaveric_training_data_cropped")
    ap.add_argument("--out", default=None, help="Output MP4 path")
    ap.add_argument("--n-frames", type=int, default=60, help="Clip length in frames (60 = 2s @ 30fps)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", type=int, default=512, help="Resize frames to this square size for G")
    ap.add_argument("--start", type=int, default=None, help="Force start index (otherwise random)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    frames = sorted(Path(args.src_dir).glob("*.png"))
    if len(frames) < args.n_frames:
        raise SystemExit(f"need {args.n_frames} frames, found {len(frames)} in {args.src_dir}")
    start = args.start if args.start is not None else random.randint(0, len(frames) - args.n_frames)
    clip = frames[start : start + args.n_frames]
    print(f"clip: {clip[0].name} .. {clip[-1].name} ({args.n_frames} frames, start={start})")

    ckpt = Path(args.checkpoints_dir) / args.name / f"{args.epoch}_net_G.pth"
    if not ckpt.exists():
        raise SystemExit(f"checkpoint not found: {ckpt}")
    print(f"loading {ckpt} on {args.device}")
    G = load_generator(ckpt, device=args.device)

    out_rows: list[np.ndarray] = []
    with torch.no_grad():
        for i, p in enumerate(clip):
            img = Image.open(p).convert("RGB")
            x = to_tensor(img, args.size).to(args.device)
            y = G(x)
            src = label(to_uint8(x), "sim (input)")
            gen = label(to_uint8(y), f"generated (epoch {args.epoch})")
            sep = np.full((args.size, 4, 3), 255, np.uint8)
            out_rows.append(np.concatenate([src, sep, gen], axis=1))
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{args.n_frames}")

    out_path = args.out or f"clip_{args.name}_epoch{args.epoch}_start{start}.mp4"
    H, W = out_rows[0].shape[:2]
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    if not writer.isOpened():
        raise SystemExit(f"cv2.VideoWriter failed to open {out_path}")
    for frame in out_rows:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    print(f"wrote {out_path} ({len(out_rows)} frames @ {args.fps} fps, {W}x{H})")


if __name__ == "__main__":
    main()
