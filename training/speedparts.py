"""Where the time goes in reading one block, ours piece by piece, on whatever card this runs on.  python speedparts.py WEIGHTS [--side 128 256]"""
import argparse, sys, time
from pathlib import Path

import torch

import here  # noqa: F401, finds the network and the pipeline
import points
from turnfield.net import across_sheets, add_up, edges_of, lap_steps, profile

ask = argparse.ArgumentParser()
ask.add_argument("weights")
ask.add_argument("--side", type=int, nargs="*", default=[128, 192, 256])
ask = ask.parse_args()
device = "cuda" if torch.cuda.is_available() else "cpu"
wait = torch.cuda.synchronize if device == "cuda" else (lambda: None)


@torch.no_grad()
def ms(do, times=10):
    do(), wait()
    begun = time.time()
    for _ in range(times):
        do()
    wait()
    return round((time.time() - begun) / times * 1000, 1)


net = points.fitting(torch.load(ask.weights, map_location="cpu", weights_only=True)).to(device).eval()
for side in ask.side:
    scan = torch.randn(1, 1, side, side, side, device=device)
    line = (torch.arange(side, device=device) - side / 2) / 80
    ramp = line.view(1, 1, 1, 1, -1).expand_as(scan).contiguous()
    way = torch.tensor([0.0, 0, 1.0], device=device).view(1, 3, 1, 1, 1)
    cast = lambda f: (lambda: torch.autocast(device, torch.bfloat16, enabled=device == "cuda").__enter__() and None or f())
    across, _ = across_sheets(scan, way)
    turned = [torch.randn(1, *across.shape[2:], device=device) for _ in range(3)]
    laps = torch.randn(1, 2, *across.shape[2:], device=device)
    steps = [trust * seen for seen, trust in zip(*lap_steps(laps))]

    def whole(count):
        with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            net(scan, ramp, count=count)

    told = dict(whole=ms(lambda: whole(True)), without_count=ms(lambda: whole(False)), direction=ms(lambda: across_sheets(scan, way)), line=ms(lambda: profile(scan, across)), far_line=ms(lambda: points.far_line(scan, across)), adding_up=ms(lambda: add_up(steps)))
    print(f"side {side}: " + ", ".join(f"{k} {v} ms" for k, v in told.items()) + f"; {told['whole'] / (side / 128) ** 3:.1f} ms for every 128 block's worth", flush=True)
