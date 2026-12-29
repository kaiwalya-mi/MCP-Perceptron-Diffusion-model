import torch
from model import Renderer, extension


def check():
    torch.manual_seed(12)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Renderer().cuda()
    largest = 0.0
    for count in [0, 1, 15, 16, 17, 257, 4096]:
        xy = torch.rand(count, 2, device="cuda", requires_grad=True)
        expected = model(xy)
        actual = model(xy, "fused")
        direct = extension().render(xy.detach(), tuple(model.parameters()), False)
        for output in (actual, direct):
            torch.testing.assert_close(output, expected, atol=2e-5, rtol=1e-4)
        if count:
            largest = max(largest, (actual - expected).abs().max().item())
            direction = torch.randn_like(expected) / count
            inputs = [xy, *model.parameters()]
            expected_grads = torch.autograd.grad(expected, inputs, direction)
            actual_grads = torch.autograd.grad(actual, inputs, direction)
            for a, b in zip(actual_grads, expected_grads):
                torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-4)
    return largest


if __name__ == "__main__":
    print(f"Output and gradient checks passed. Largest RGB difference: {check():.3g}")
