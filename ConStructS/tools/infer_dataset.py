"""
Batch-translate every image in a source directory through a trained CUT
generator and write outputs to a parallel directory using the same filenames,
so each (source, generated) pair shares a name — ready to use as paired data.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.networks import define_G  # noqa: E402


class ImageDirDataset(Dataset):
    def __init__(self, src_dir: Path, size: int, skip_names: set[str]) -> None:
        all_paths = sorted(src_dir.glob("*.png"))
        self.paths = [p for p in all_paths if p.name not in skip_names]
        self.size = size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        p = self.paths[idx]
        img = Image.open(p).convert("RGB").resize((self.size, self.size), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(img)).float() / 255.0
        x = x.permute(2, 0, 1)
        x = (x - 0.5) / 0.5
        return p.name, x


def load_generator(
    ckpt_path: Path,
    ngf: int = 64,
    netG: str = "resnet_9blocks",
    norm: str = "instance",
    no_dropout: bool = True,
    device: str = "cuda",
) -> torch.nn.Module:
    opt_like = SimpleNamespace(
        input_nc=3, output_nc=3, ngf=ngf, netG=netG, normG=norm,
        no_dropout=no_dropout, no_antialias=False, no_antialias_up=False,
        init_type="xavier", init_gain=0.02,
    )
    net = define_G(
        input_nc=3, output_nc=3, ngf=ngf, netG=netG, norm=norm,
        use_dropout=not no_dropout, init_type="xavier", init_gain=0.02,
        no_antialias=False, no_antialias_up=False, gpu_ids=[], opt=opt_like,
    )
    state = torch.load(ckpt_path, map_location="cpu")
    state = {k.replace("module.", "", 1): v for k, v in state.items()}
    net.load_state_dict(state)
    net.eval().to(device)
    return net


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epoch", default="latest", help="'latest' or an epoch number")
    ap.add_argument("--checkpoints-dir", default="./checkpoints")
    ap.add_argument("--name", default="constructs_run1")
    ap.add_argument("--src-dir", default="./datasets/cadaveric_training_data_cropped")
    ap.add_argument("--out-dir", default=None,
                    help="Default: ./datasets/cadaveric_translated_<name>_<epoch>")
    ap.add_argument("--size", type=int, default=512,
                    help="Resize side; outputs will be size x size")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--overwrite", action="store_true",
                    help="Redo files that already exist in --out-dir")
    args = ap.parse_args()

    src = Path(args.src_dir)
    out = Path(args.out_dir) if args.out_dir else Path(
        f"datasets/cadaveric_translated_{args.name}_{args.epoch}"
    )
    out.mkdir(parents=True, exist_ok=True)

    skip = set() if args.overwrite else {p.name for p in out.glob("*.png")}
    if args.overwrite and (skip_existing := sum(1 for _ in out.glob("*.png"))):
        print(f"--overwrite set; will redo {skip_existing} existing files in {out}")

    ds = ImageDirDataset(src, args.size, skip)
    print(f"processing {len(ds)} images (skipping {len(skip)} already done) -> {out}")
    if len(ds) == 0:
        print("nothing to do.")
        return

    ckpt = Path(args.checkpoints_dir) / args.name / f"{args.epoch}_net_G.pth"
    if not ckpt.exists():
        raise SystemExit(f"checkpoint not found: {ckpt}")
    print(f"loading {ckpt} on {args.device}")
    G = load_generator(ckpt, device=args.device)

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(args.device != "cpu"),
    )

    done = 0
    with torch.no_grad():
        for names, x in loader:
            x = x.to(args.device, non_blocking=True)
            y = G(x)
            y = ((y.clamp(-1, 1) + 1.0) / 2.0).mul(255.0).byte()
            y = y.permute(0, 2, 3, 1).cpu().numpy()
            for name, arr in zip(names, y):
                Image.fromarray(arr).save(out / name, compress_level=1)
            done += len(names)
            if done % (args.batch_size * 25) == 0 or done >= len(ds):
                print(f"  {done}/{len(ds)}")

    print(f"done. outputs in {out}")


if __name__ == "__main__":
    main()
