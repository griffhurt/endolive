from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import os

import numpy as np
from PIL import Image

SRC = Path("datasets/cadaveric_training_data")
DST = Path("datasets/cadaveric_training_data_cropped")


def process_one(path: Path) -> str:
    out = DST / path.name
    if out.exists():
        return f"skip {path.name}"
    im = Image.open(path).convert("RGB")
    g = np.asarray(im.convert("L"))
    mask = g > 50
    row_counts = mask.sum(axis=1)
    col_counts = mask.sum(axis=0)
    ys = np.where(row_counts >= 50)[0]
    xs = np.where(col_counts >= 50)[0]
    if len(xs) == 0 or len(ys) == 0:
        return f"empty {path.name}"
    x0, x1 = xs[0], xs[-1] + 1
    y0, y1 = ys[0], ys[-1] + 1
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    half = side // 2
    l = max(0, cx - half); r = min(im.width, cx + half)
    t = max(0, cy - half); b = min(im.height, cy + half)
    im.crop((l, t, r, b)).save(out, compress_level=1)
    return path.name


def main() -> None:
    DST.mkdir(exist_ok=True)
    srcs = sorted(SRC.glob("*.png"))
    workers = max(1, (os.cpu_count() or 2) - 1)
    print(f"processing {len(srcs)} images from {SRC} -> {DST} with {workers} workers")

    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process_one, p) for p in srcs]
        for fut in as_completed(futures):
            fut.result()
            done += 1
            if done % 1000 == 0:
                print(f"  {done}/{len(srcs)}")
    print("done")


if __name__ == "__main__":
    main()
