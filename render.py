import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from model import Renderer


def main():
    parser = argparse.ArgumentParser(description="Fit a painting from its pixel coordinates.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--side", type=int, default=128)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--backend", choices=["torch", "fused"], default="torch")
    parser.add_argument("--output", type=Path, default=Path("reconstruction.png"))
    args = parser.parse_args()
    if min(args.side, args.steps) < 1:
        parser.error("Use a positive size and step count")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.backend == "fused" and device == "cpu":
        parser.error("The fused renderer needs an NVIDIA GPU")
    torch.manual_seed(7)
    with Image.open(args.image) as source:
        image = source.convert("RGB").resize((args.side, args.side))
    target = torch.tensor(np.array(image), device=device).reshape(-1, 3).float() / 255
    axis = torch.arange(args.side, device=device) / args.side
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    xy = torch.stack((x, y), -1).reshape(-1, 2)
    model = Renderer().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(args.steps):
        indices = torch.randint(len(xy), (1024,), device=device)
        loss = torch.nn.functional.mse_loss(model(xy[indices], args.backend), target[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        pixels = torch.cat([model(batch, args.backend) for batch in xy.split(4096)])
        pixels = pixels.clamp(0, 1).mul(255).round().byte().view(args.side, args.side, 3)
    Image.fromarray(pixels.cpu().numpy()).save(args.output)


if __name__ == "__main__":
    main()
