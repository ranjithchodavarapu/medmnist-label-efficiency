"""
Save some MedMNIST test images as files, to try the upload button in app.py.
2D datasets -> .png, 3D datasets -> .npy. The true class is in the file name.

    python export_test_images.py --dataset bloodmnist --size 224 --per_class 2
    python export_test_images.py --dataset organmnist3d --size 64 --per_class 1

Files go to test_images/<dataset>_<size>px/
"""
import argparse
import os

import numpy as np
from PIL import Image
import medmnist
from medmnist import INFO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--per_class", type=int, default=2)
    p.add_argument("--data_root", default="./data")
    a = p.parse_args()

    info = INFO[a.dataset]
    ds = getattr(medmnist, info["python_class"])(split="test", download=True, size=a.size, root=a.data_root)
    y = ds.labels.reshape(-1)
    out = os.path.join("test_images", f"{a.dataset}_{a.size}px")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)
    n = 0
    for c in np.unique(y):
        name = info["label"][str(c)].replace(" ", "_").replace("/", "-")[:30]
        for i in rng.choice(np.where(y == c)[0], min(a.per_class, (y == c).sum()), replace=False):
            img = ds.imgs[i]
            if img.ndim == 3 and img.shape[-1] != 3:  # 3D volume (D, H, W)
                np.save(os.path.join(out, f"{name}_{i}.npy"), img)
            else:
                Image.fromarray(img).save(os.path.join(out, f"{name}_{i}.png"))
            n += 1
    print(f"saved {n} files to {out}/")


if __name__ == "__main__":
    main()
