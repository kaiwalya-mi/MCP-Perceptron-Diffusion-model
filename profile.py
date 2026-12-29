import argparse
import torch
from model import Renderer, extension


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["staged", "direct"])
    parser.add_argument("--batch", type=int, default=4096)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("Use a positive batch size")
    torch.manual_seed(7)
    model = Renderer().cuda()
    xy = torch.rand(args.batch, 2, device="cuda")
    kernel = extension()
    for _ in range(2):
        kernel.render(xy, tuple(model.parameters()), args.mode == "staged")
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
