"""Check the environment and gradients without training a model."""

import argparse
import platform

import numpy as np
import torch


def check_device(device: str) -> None:
    """Verify y=x² and dy/dx=2x at x=3 on the requested device."""
    x = torch.tensor(3.0, device=device, requires_grad=True)
    y = x.square()

    y.backward()

    # Moving to CPU also waits for GPU results before checking them.
    torch.testing.assert_close(y.detach().cpu(), torch.tensor(9.0))
    torch.testing.assert_close(x.grad.cpu(), torch.tensor(6.0))

    print(f"PASS [{device}]: result={y.item()}, gradient={x.grad.item()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        choices=("all", "cpu", "mps"),
        default="all",
        help="Default: check CPU and Apple GPU when available. mps requires GPU support.",
    )
    args = parser.parse_args()

    print(f"Python: {platform.python_version()} ({platform.machine()})")
    print(f"PyTorch: {torch.__version__}")
    print(f"NumPy: {np.__version__}")

    mps_available = torch.backends.mps.is_available()
    print(f"Apple GPU available: {mps_available}")

    if args.device in ("all", "cpu"):
        check_device("cpu")

    if args.device == "mps" and not mps_available:
        raise RuntimeError("Apple GPU requested, but PyTorch MPS is unavailable.")

    if args.device in ("all", "mps"):
        if mps_available:
            check_device("mps")
        else:
            print("SKIP [mps]: unavailable; CPU check completed.")

    # This also checks the NumPy bridge that previously emitted a warning.
    array = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    torch.testing.assert_close(torch.from_numpy(array), torch.tensor([1.0, 2.0, 3.0]))

    print("PASS: NumPy integration")
    print("Setup checks passed. No model was trained.")


if __name__ == "__main__":
    main()
