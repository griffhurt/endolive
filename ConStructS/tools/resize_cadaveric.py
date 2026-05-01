from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import os

from PIL import Image

SRC = Path("datasets/cadaveric_training_data_cropped")
DST = Path("datasets/cadaveric_training_data_cropped_512")
SIZE = 512


def process_one(path: Path) -> str:
    out = DST / path.name
    if out.exists():
        return f"skip {path.name}"
    im = Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
    im.save(out, compress_level=1)
    return path.name


def main() -> None:
    DST.mkdir(exist_ok=True)
    srcs = sorted(SRC.glob("*.png"))
    workers = max(1, (os.cpu_count() or 2) - 1)
    print(f"resizing {len(srcs)} images from {SRC} -> {DST} @ {SIZE}x{SIZE} with {workers} workers")

    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process_one, p) for p in srcs]
        for fut in as_completed(futures):
            fut.result()
            done += 1
            if done % 2000 == 0:
                print(f"  {done}/{len(srcs)}")
    print("done")


if __name__ == "__main__":
    main()
