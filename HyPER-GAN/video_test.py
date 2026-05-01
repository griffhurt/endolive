import cv2
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import os
import time
import threading
import queue

def parse_args():
    parser = argparse.ArgumentParser(description="Video Processing Script")

    parser.add_argument(
        "--input_video",
        type=str,
        required=True,
        help="Path to input video file (.mkv)"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./resvid",
        help="Directory to save results"
    )

    parser.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="Path to checkpoint (.pth)"
    )

    return parser.parse_args()


DEVICE = "cuda:1"   # or "cpu"


# =========================================================
# Model definition
# =========================================================

class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1),
            nn.InstanceNorm2d(c),
            nn.ReLU(True),
            nn.Conv2d(c, c, 3, 1, 1),
            nn.InstanceNorm2d(c)
        )

    def forward(self, x):
        return x + self.block(x)


class UNetGenerator(nn.Module):
    def __init__(self, in_ch=3, base_ch=64):
        super().__init__()

        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 4, 2, 1),
            nn.ReLU(True)
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, 4, 2, 1),
            nn.InstanceNorm2d(base_ch * 2),
            nn.ReLU(True)
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch * 4, 4, 2, 1),
            nn.InstanceNorm2d(base_ch * 4),
            nn.ReLU(True)
        )

        self.middle = nn.Sequential(
            *[ResBlock(base_ch * 4) for _ in range(4)]
        )

        self.dec3 = nn.Sequential(
            nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 4, 2, 1),
            nn.InstanceNorm2d(base_ch * 2),
            nn.ReLU(True)
        )
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(base_ch * 4, base_ch, 4, 2, 1),
            nn.InstanceNorm2d(base_ch),
            nn.ReLU(True)
        )
        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(base_ch * 2, in_ch, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)

        m = self.middle(e3)

        d3 = self.dec3(m)
        d2 = self.dec2(torch.cat([d3, e2], dim=1))
        out = self.dec1(torch.cat([d2, e1], dim=1))
        return out


# =========================================================
# Video inference
# =========================================================

@torch.no_grad()
def enhance_video():
    device = torch.device(DEVICE)

    # Load model
    G = UNetGenerator().to(device)
    G.load_state_dict(torch.load(CKPT_PATH, map_location=device))
    G.eval()

    # Open video
    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {INPUT_VIDEO}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Output
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (Path(INPUT_VIDEO).stem + "_enhanced.mp4")

    crop_size = min(height, width)
    out_size = 512
    y0 = (height - crop_size) // 2
    x0 = (width  - crop_size) // 2

    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (out_size * 2, out_size)
    )

    print(f"[INFO] Processing {n_frames} frames...")
    frame_id = 0
    t_start = time.perf_counter()
    t_last = t_start
    last_frame_id = 0

    in_queue  = queue.Queue(maxsize=4)
    out_queue = queue.Queue(maxsize=4)

    def reader_loop():
        while True:
            ret, frame = cap.read()
            if not ret:
                in_queue.put(None)
                return
            crop = frame[y0:y0+crop_size, x0:x0+crop_size]
            in_queue.put(crop)

    def writer_loop():
        while True:
            item = out_queue.get()
            if item is None:
                return
            crop_bgr, out_rgb = item
            # Resize the input crop to match the model output
            left  = cv2.resize(crop_bgr, (out_size, out_size), interpolation=cv2.INTER_AREA)
            right = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
            side_by_side = np.hstack([left, right])
            writer.write(side_by_side)

    reader_t = threading.Thread(target=reader_loop, daemon=True)
    writer_t = threading.Thread(target=writer_loop, daemon=True)
    reader_t.start()
    writer_t.start()

    stage_keys = ["in_queue_get", "to_device", "gpu_preprocess", "inference", "to_host", "out_queue_put"]
    stage_acc = {k: 0.0 for k in stage_keys}
    stage_total = {k: 0.0 for k in stage_keys}

    while True:
        ts = [time.perf_counter()]
        crop = in_queue.get()
        if crop is None:
            out_queue.put(None)
            break
        ts.append(time.perf_counter())

        # Upload uint8 BGR crop to device
        img_u8 = torch.from_numpy(crop).to(device, non_blocking=True)
        ts.append(time.perf_counter())

        # GPU preprocess: BGR to RGB, HWC to NCHW, uint8 to float, normalize, resize
        img = img_u8[:, :, [2, 1, 0]].permute(2, 0, 1).unsqueeze(0).float().div_(127.5).sub_(1.0)
        img = F.interpolate(img, size=(out_size, out_size), mode="bilinear", align_corners=False)
        ts.append(time.perf_counter())

        # Inference and postprocess
        out = G(img)[0]
        out = (out * 0.5 + 0.5).clamp(0, 1)
        ts.append(time.perf_counter())

        # Device to host + uint8 cast
        out_np = (out.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        ts.append(time.perf_counter())

        out_queue.put((crop, out_np))
        ts.append(time.perf_counter())

        for k, dt in zip(stage_keys, [ts[i+1] - ts[i] for i in range(len(stage_keys))]):
            stage_acc[k] += dt
            stage_total[k] += dt

        frame_id += 1
        if frame_id % 50 == 0:
            t_now = time.perf_counter()
            window = frame_id - last_frame_id
            inst_fps = window / (t_now - t_last)
            avg_fps = frame_id / (t_now - t_start)
            print(f"  processed {frame_id}/{n_frames} frames  |  {inst_fps:.2f} FPS (last 50)  |  {avg_fps:.2f} FPS (avg)")
            bits = "  ".join(f"{k}={stage_acc[k]/window*1000:6.2f}ms" for k in stage_keys)
            total_ms = sum(stage_acc.values()) / window * 1000
            print(f"    per-frame avg: {bits}  |  total={total_ms:6.2f}ms")
            for k in stage_keys:
                stage_acc[k] = 0.0
            t_last = t_now
            last_frame_id = frame_id

    reader_t.join()
    writer_t.join()
    cap.release()
    writer.release()
    elapsed = time.perf_counter() - t_start
    avg_fps = frame_id / elapsed if elapsed > 0 else 0.0
    print(f"Enhanced video saved to: {out_path}")
    print(f"Processed {frame_id} frames in {elapsed:.2f}s ({avg_fps:.2f} FPS avg)")
    if frame_id > 0:
        avg_inference_ms = stage_total["inference"] / frame_id * 1000
        print(f"Average inference time: {avg_inference_ms:.2f} ms/frame  ({1000/avg_inference_ms:.2f} FPS, GPU only)")
        bits = "  ".join(f"{k}={stage_total[k]/frame_id*1000:6.2f}ms" for k in stage_keys)
        print(f"Per-stage lifetime avg: {bits}")


#python video_test.py --input_video ./test_videos/001.mp4 --output_dir ./ --ckpt ./pretrained_models/gta2cs.pth
if __name__ == "__main__":
    args = parse_args()

    INPUT_VIDEO = args.input_video
    OUTPUT_DIR  = args.output_dir
    CKPT_PATH   = args.ckpt

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Input video:", INPUT_VIDEO)
    print("Output dir:", OUTPUT_DIR)
    print("Checkpoint:", CKPT_PATH)

    enhance_video()
