"""
Quick check that every model builds, loads its pretrained weights and runs forward + backward.
Run this once on the GPU server before sweep_extra.py:

    python selftest_models.py
"""
import torch

from train import build_model

CASES = [
    # (model, input shape (B, C, ...), n_classes)
    ("resnet18_2d", (4, 3, 64, 64), 8),
    ("deit_small", (4, 3, 64, 64), 8),
    ("r3d18", (2, 3, 64, 64, 64), 2),
    ("inflated_resnet18", (2, 3, 64, 64, 64), 11),
    ("medicalnet_resnet18", (2, 3, 64, 64, 64), 11),
]

dev = "cuda" if torch.cuda.is_available() else "cpu"
ok = True
for name, shape, n_cls in CASES:
    for init in ["scratch", "pretrained"]:
        try:
            model, _ = build_model(name, init, n_cls)
            model.to(dev).train()
            x = torch.randn(*shape, device=dev)
            out = model(x)
            out.sum().backward()
            assert out.shape == (shape[0], n_cls), out.shape
            n_par = sum(p.numel() for p in model.parameters()) / 1e6
            print(f"OK    {name:20s} {init:10s} output {tuple(out.shape)}  {n_par:.1f}M params")
        except Exception as e:  # report and continue
            ok = False
            print(f"FAIL  {name:20s} {init:10s} {type(e).__name__}: {e}")
print("\nall models OK" if ok else "\nsome models FAILED: paste this output")
