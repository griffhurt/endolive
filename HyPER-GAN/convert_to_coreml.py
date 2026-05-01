import argparse
from pathlib import Path

import torch
import torch.nn as nn
import coremltools as ct

# Define the model so coremltools can perform the conversion

class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1),
            nn.InstanceNorm2d(c),
            nn.ReLU(True),
            nn.Conv2d(c, c, 3, 1, 1),
            nn.InstanceNorm2d(c),
        )

    def forward(self, x):
        return x + self.block(x)


class UNetGenerator(nn.Module):
    def __init__(self, in_ch=3, base_ch=64):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(in_ch, base_ch, 4, 2, 1), nn.ReLU(True))
        self.enc2 = nn.Sequential(nn.Conv2d(base_ch, base_ch * 2, 4, 2, 1), nn.InstanceNorm2d(base_ch * 2), nn.ReLU(True))
        self.enc3 = nn.Sequential(nn.Conv2d(base_ch * 2, base_ch * 4, 4, 2, 1), nn.InstanceNorm2d(base_ch * 4), nn.ReLU(True))
        self.middle = nn.Sequential(*[ResBlock(base_ch * 4) for _ in range(4)])
        self.dec3 = nn.Sequential(nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 4, 2, 1), nn.InstanceNorm2d(base_ch * 2), nn.ReLU(True))
        self.dec2 = nn.Sequential(nn.ConvTranspose2d(base_ch * 4, base_ch, 4, 2, 1), nn.InstanceNorm2d(base_ch), nn.ReLU(True))
        self.dec1 = nn.Sequential(nn.ConvTranspose2d(base_ch * 2, in_ch, 4, 2, 1), nn.Tanh())

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        m = self.middle(e3)
        d3 = self.dec3(m)
        d2 = self.dec2(torch.cat([d3, e2], dim=1))
        return self.dec1(torch.cat([d2, e1], dim=1))


class CoreMLWrapper(nn.Module):
    """
    CoreML's ImageType bakes input scale/bias for us, but cannot bake output
    scale/bias. We rescale Tanh's [-1, 1] output to [0, 255] inside the graph
    so CoreML can emit an ImageType output directly (no MLMultiArray copy).
    """
    def __init__(self, generator):
        super().__init__()
        self.generator = generator

    def forward(self, x):
        out = self.generator(x)
        out = (out + 1.0) * 127.5
        return out.clamp(0.0, 255.0)


def parse_args():
    p = argparse.ArgumentParser(description="Convert UNetGenerator to CoreML (.mlpackage)")
    p.add_argument("--ckpt", type=str, required=True, help="Path to generator .pth")
    p.add_argument("--out",  type=str, default="generator.mlpackage", help="Output .mlpackage path")
    p.add_argument("--size", type=int, default=512, help="Fixed input H=W")
    return p.parse_args()


def main():
    args = parse_args()
    size = args.size

    print(f"[INFO] Loading checkpoint: {args.ckpt}")
    G = UNetGenerator()
    state = torch.load(args.ckpt, map_location="cpu")
    G.load_state_dict(state)
    G.eval()

    wrapped = CoreMLWrapper(G).eval()

    print(f"[INFO] Tracing at {size}x{size}...")
    example = torch.rand(1, 3, size, size) * 2.0 - 1.0  # match training input range
    with torch.no_grad():
        traced = torch.jit.trace(wrapped, example)

    # ImageType bakes the (pixel/127.5) - 1 normalization on input.
    image_input = ct.ImageType(
        name="input",
        shape=(1, 3, size, size),
        scale=1.0 / 127.5,
        bias=[-1.0, -1.0, -1.0],
        color_layout=ct.colorlayout.RGB,
    )
    image_output = ct.ImageType(
        name="output",
        color_layout=ct.colorlayout.RGB,
    )

    print("Converting to CoreML mlprogram (fp16)...")
    mlmodel = ct.convert(
        traced,
        inputs=[image_input],
        outputs=[image_output],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS17,
    )

    mlmodel.short_description = "EndoLive HyPER-GAN"
    mlmodel.input_description["input"] = f"Cadaveric image, {size}x{size}"
    mlmodel.output_description["output"] = f"Live surgical image, {size}x{size}"

    out_path = Path(args.out)
    if out_path.exists():
        # mlpackage is a directory; coremltools requires a clean target
        import shutil
        shutil.rmtree(out_path) if out_path.is_dir() else out_path.unlink()
    mlmodel.save(str(out_path))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
