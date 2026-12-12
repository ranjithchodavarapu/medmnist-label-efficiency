"""
One training run for the MedMNIST label-efficiency study.

Example:
    python train.py --dataset bloodmnist --model resnet18_2d --init pretrained --fraction 0.1 --seed 0

Models
    resnet18_2d        2D ResNet-18            (scratch | ImageNet)          -> 2D datasets
    r3d18              3D-native ResNet-18     (scratch | Kinetics-400)      -> 3D datasets
    inflated_resnet18  2D ResNet-18 inflated   (scratch | ImageNet-inflated) -> 3D datasets
                       to 3D. Together with resnet18_2d this is the "common model":
                       the same architecture and the same ImageNet weights used for 2D and 3D.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import medmnist
from medmnist import INFO
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

DATASETS_3D = {"vesselmnist3d", "synapsemnist3d", "organmnist3d"}
NORM = {
    "imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    "kinetics": ([0.43216, 0.394666, 0.37645], [0.22803, 0.22145, 0.216989]),
}


def run_name(a):
    return f"{a.dataset}_{a.model}_{a.init}_aug{int(a.aug)}_f{a.fraction}_s{a.seed}"


# ----------------------------------------------------------------------------- data
def load_split(flag, split, size, root):
    info = INFO[flag]
    data_class = getattr(medmnist, info["python_class"])
    ds = data_class(split=split, download=True, size=size, root=root)
    imgs, labels = ds.imgs, ds.labels
    scale = 255.0 if imgs.dtype == np.uint8 else 1.0
    x = torch.from_numpy(imgs)
    if flag in DATASETS_3D or x.ndim == 3:  # 3D (N,D,H,W) or grayscale 2D (N,H,W)
        x = x.unsqueeze(1)
    else:                                   # RGB 2D (N,H,W,3)
        x = x.permute(0, 3, 1, 2)
    y = torch.from_numpy(labels.reshape(-1).astype(np.int64))
    return x.contiguous(), y, scale, len(info["label"])


def stratified_subset(y, fraction, seed, min_per_class):
    """Per-class sampling so rare classes survive small fractions.
    The subset depends only on the seed, so every condition sees the same images
    for a given seed (paired comparison)."""
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        ci = np.where(y == c)[0]
        n = min(len(ci), max(min_per_class, int(round(fraction * len(ci)))))
        idx.append(rng.choice(ci, n, replace=False))
    return np.sort(np.concatenate(idx))


def augment(x, max_shift):
    """Label-safe augmentation: random translation + brightness/contrast jitter.
    No flips/rotations: OCT has a fixed orientation and OrganMNIST3D has
    left/right organ classes, so flips could change the correct label."""
    b, sp = x.shape[0], x.shape[2:]
    xp = F.pad(x, [max_shift] * (2 * len(sp)), mode="replicate")
    shifts = torch.randint(0, 2 * max_shift + 1, (b, len(sp)))
    out = torch.empty_like(x)
    for i in range(b):
        sl = (slice(None),) + tuple(slice(int(s), int(s) + n) for s, n in zip(shifts[i], sp))
        out[i] = xp[i][sl]
    view = (b,) + (1,) * (x.ndim - 1)
    contrast = torch.empty(view, device=x.device).uniform_(0.8, 1.2)
    bright = torch.empty(view, device=x.device).uniform_(-0.1, 0.1)
    m = out.mean(dim=tuple(range(1, x.ndim)), keepdim=True)
    return ((out - m) * contrast + m + bright).clamp(0, 1)


def prep(xb, scale, mean, std, aug=False, max_shift=0):
    x = xb.float() / scale
    if x.shape[1] == 1:
        x = x.repeat(1, 3, *([1] * (x.ndim - 2)))
    if aug:
        x = augment(x, max_shift)
    return (x - mean) / std


# ----------------------------------------------------------------------------- models
def inflate_2d_to_3d(module):
    """I3D-style inflation: copy each 2D kernel along depth and divide by depth."""
    for name, child in module.named_children():
        if isinstance(child, nn.Conv2d):
            k, s, p = child.kernel_size, child.stride, child.padding
            new = nn.Conv3d(child.in_channels, child.out_channels,
                            kernel_size=(k[0], *k), stride=(s[0], *s), padding=(p[0], *p),
                            bias=child.bias is not None)
            with torch.no_grad():
                new.weight.copy_(child.weight.unsqueeze(2).repeat(1, 1, k[0], 1, 1) / k[0])
                if child.bias is not None:
                    new.bias.copy_(child.bias)
            setattr(module, name, new)
        elif isinstance(child, nn.BatchNorm2d):
            new = nn.BatchNorm3d(child.num_features)
            new.load_state_dict(child.state_dict())
            setattr(module, name, new)
        elif isinstance(child, nn.MaxPool2d):
            setattr(module, name, nn.MaxPool3d(child.kernel_size, child.stride, child.padding))
        elif isinstance(child, nn.AdaptiveAvgPool2d):
            setattr(module, name, nn.AdaptiveAvgPool3d(1))
        else:
            inflate_2d_to_3d(child)
    return module


# ----------------------------------------------------------------------------- MedicalNet (Med3D)
class ShortcutA(nn.Module):
    """MedicalNet 'type A' shortcut: strided identity + zero-padded channels (no parameters).
    (The original code detaches this path with .data; here gradients flow normally.)"""
    def __init__(self, planes, stride):
        super().__init__()
        self.planes, self.stride = planes, stride

    def forward(self, x):
        if self.stride > 1:
            x = x[:, :, ::self.stride, ::self.stride, ::self.stride]
        return F.pad(x, (0, 0, 0, 0, 0, 0, 0, self.planes - x.shape[1]))


class MedBasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, dilation=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv3d(inplanes, planes, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = nn.Conv3d(planes, planes, 3, padding=dilation, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        identity = x if self.downsample is None else self.downsample(x)
        return self.relu(out + identity)


class MedicalNetResNet18(nn.Module):
    """3D ResNet-18 with the same layout and parameter names as Tencent MedicalNet (Med3D),
    pretrained on 23 medical segmentation datasets. Single-channel input, z-scored per volume
    (as in MedicalNet); layer3/layer4 use dilation instead of stride."""
    WEIGHTS = ("TencentMedicalNet/MedicalNet-Resnet18", "resnet_18_23dataset.pth")

    def __init__(self, n_classes, pretrained):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv3d(1, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 2)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, dilation=2)
        self.layer4 = self._make_layer(512, 2, dilation=4)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(512, n_classes)
        for mod in self.modules():
            if isinstance(mod, nn.Conv3d):
                nn.init.kaiming_normal_(mod.weight, mode="fan_out", nonlinearity="relu")
        if pretrained:
            self.load_medicalnet()

    def _make_layer(self, planes, blocks, stride=1, dilation=1):
        down = ShortcutA(planes, stride) if (stride != 1 or self.inplanes != planes) else None
        layers = [MedBasicBlock(self.inplanes, planes, stride, dilation, down)]
        self.inplanes = planes
        layers += [MedBasicBlock(planes, planes, dilation=dilation) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def load_medicalnet(self):
        path = get_medicalnet_weights()
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        sd = ckpt.get("state_dict", ckpt)
        sd = {k.replace("module.", "", 1): v for k, v in sd.items() if not k.startswith(("module.conv_seg", "conv_seg"))}
        missing, unexpected = self.load_state_dict(sd, strict=False)
        # fc is our new head; very old checkpoints may lack BatchNorm's num_batches_tracked counters
        missing = [k for k in missing if not k.startswith("fc.") and not k.endswith("num_batches_tracked")]
        if missing or unexpected:
            raise RuntimeError(f"MedicalNet weights did not match. missing={missing[:5]} unexpected={unexpected[:5]}")

    def forward(self, x):
        x = x[:, :1]  # inputs arrive as 3 identical channels; MedicalNet expects one
        x = (x - x.mean(dim=(2, 3, 4), keepdim=True)) / (x.std(dim=(2, 3, 4), keepdim=True) + 1e-5)
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(torch.flatten(self.pool(x), 1))


def get_medicalnet_weights():
    from huggingface_hub import hf_hub_download
    return hf_hub_download(*MedicalNetResNet18.WEIGHTS)


# ----------------------------------------------------------------------------- ViT
class ResizeTo(nn.Module):
    """Upsamples 64 px inputs to the 224 px resolution the pretrained ViT was trained on."""
    def __init__(self, model, size=224):
        super().__init__()
        self.model, self.size = model, size

    def forward(self, x):
        return self.model(F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False))


MODELS_2D = {"resnet18_2d", "deit_small"}
MODELS_3D = {"r3d18", "inflated_resnet18", "medicalnet_resnet18"}


def build_model(name, init, n_classes):
    pre = init == "pretrained"
    if name == "medicalnet_resnet18":
        return MedicalNetResNet18(n_classes, pre), "imagenet"  # z-scored inside the model
    if name == "deit_small":
        import timm  # DeiT-Small: ViT with 22M params, supervised ImageNet-1k pretraining
        return ResizeTo(timm.create_model("deit_small_patch16_224.fb_in1k", pretrained=pre,
                                          num_classes=n_classes)), "imagenet"
    if name == "resnet18_2d":
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pre else None)
        norm = "imagenet"
    elif name == "r3d18":
        m = torchvision.models.video.r3d_18(weights="KINETICS400_V1" if pre else None)
        norm = "kinetics"
    elif name == "inflated_resnet18":
        m = inflate_2d_to_3d(torchvision.models.resnet18(weights="IMAGENET1K_V1" if pre else None))
        if not pre:  # proper 3D init instead of inflated random weights
            for mod in m.modules():
                if isinstance(mod, nn.Conv3d):
                    nn.init.kaiming_normal_(mod.weight, mode="fan_out", nonlinearity="relu")
        norm = "imagenet"
    else:
        raise ValueError(name)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m, norm


# ----------------------------------------------------------------------------- metrics
def ece_score(probs, y, n_bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    correct = pred == y
    edges = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def compute_metrics(logits, y):
    probs = torch.softmax(torch.from_numpy(logits).double(), 1).numpy()
    pred = probs.argmax(1)
    if probs.shape[1] == 2:
        auc = roc_auc_score(y, probs[:, 1])
    else:
        auc = roc_auc_score(y, probs, multi_class="ovr", average="macro")
    return {
        "acc": float(accuracy_score(y, pred)),
        "auc": float(auc),
        "f1": float(f1_score(y, pred, average="macro")),
        "ece": ece_score(probs, y),
        "nll": float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean()),
    }


@torch.no_grad()
def predict(model, x, scale, mean, std, bs):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = prep(x[i:i + bs], scale, mean, std)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(xb).float())
    return torch.cat(out).cpu().numpy()


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", required=True, choices=sorted(MODELS_2D | MODELS_3D))
    p.add_argument("--init", required=True, choices=["scratch", "pretrained"])
    p.add_argument("--aug", type=int, default=0)
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--steps", type=int, default=None, help="default: 5000 (2D) / 3000 (3D)")
    p.add_argument("--batch_size", type=int, default=None, help="default: 128 (2D) / 32 (3D)")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=0, help="linear warmup steps before cosine decay (0 = none)")
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--min_per_class", type=int, default=2)
    p.add_argument("--save_model", type=int, default=0, help="1 = save best weights (needed for Grad-CAM)")
    p.add_argument("--val_fraction", type=float, default=None,
                   help="use only this stratified fraction of the official val set (default: full val set)")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--out_dir", default="./results")
    a = p.parse_args()

    is3d = a.dataset in DATASETS_3D
    if a.model not in (MODELS_3D if is3d else MODELS_2D):
        raise SystemExit(f"{a.model} cannot be used on {a.dataset}: 2D models {sorted(MODELS_2D)}, "
                         f"3D models {sorted(MODELS_3D)}")
    steps = a.steps or (3000 if is3d else 5000)
    bs = a.batch_size or (32 if is3d else 128)

    os.makedirs(a.data_root, exist_ok=True)
    os.makedirs(a.out_dir, exist_ok=True)
    name = run_name(a)
    out_json = os.path.join(a.out_dir, name + ".json")
    if os.path.exists(out_json):
        print("already done:", name)
        return

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    t0 = time.time()

    xtr, ytr, scale, n_cls = load_split(a.dataset, "train", a.size, a.data_root)
    xva, yva, _, _ = load_split(a.dataset, "val", a.size, a.data_root)
    xte, yte, _, _ = load_split(a.dataset, "test", a.size, a.data_root)

    sub = stratified_subset(ytr.numpy(), a.fraction, a.seed, a.min_per_class)
    xtr, ytr = xtr[sub].to(dev), ytr[sub].to(dev)
    if a.val_fraction is not None:  # realistic setting: small labeled validation set
        vsub = stratified_subset(yva.numpy(), a.val_fraction, a.seed + 1000, a.min_per_class)
        xva, yva = xva[vsub], yva[vsub]
    xva, xte = xva.to(dev), xte.to(dev)

    model, norm = build_model(a.model, a.init, n_cls)
    model.to(dev)
    shape = (1, 3) + (1,) * (3 if is3d else 2)
    mean = torch.tensor(NORM[norm][0], device=dev).view(shape)
    std = torch.tensor(NORM[norm][1], device=dev).view(shape)
    max_shift = max(1, a.size // 8)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    if a.warmup > 0:  # linear warmup, then cosine decay (used for the ViT)
        lr_lambda = lambda t: (t + 1) / a.warmup if t < a.warmup else \
            0.5 * (1 + np.cos(np.pi * (t - a.warmup) / max(1, steps - a.warmup)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    else:  # original schedule of the main experiments
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    best_auc, best_step, best_state = -1.0, 0, None
    for step in range(1, steps + 1):
        model.train()
        bi = torch.randint(len(ytr), (bs,), device=dev)
        xb = prep(xtr[bi], scale, mean, std, aug=bool(a.aug), max_shift=max_shift)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model(xb), ytr[bi])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if step % a.eval_every == 0 or step == steps:
            val_auc = compute_metrics(predict(model, xva, scale, mean, std, bs * 2), yva.numpy())["auc"]
            if val_auc > best_auc:
                best_auc, best_step = val_auc, step
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"step {step:5d}  loss {loss.item():.4f}  val_auc {val_auc:.4f}  best {best_auc:.4f}@{best_step}",
                  flush=True)

    model.load_state_dict(best_state)
    if a.save_model:
        os.makedirs(os.path.join(a.out_dir, "models"), exist_ok=True)
        torch.save({k: v.cpu() for k, v in best_state.items()},
                   os.path.join(a.out_dir, "models", name + ".pt"))
    val_logits = predict(model, xva, scale, mean, std, bs * 2)
    test_logits = predict(model, xte, scale, mean, std, bs * 2)
    test_m = compute_metrics(test_logits, yte.numpy())

    # logits are kept for reliability diagrams and temperature scaling (fit on val, apply to test)
    np.savez_compressed(os.path.join(a.out_dir, name + ".npz"),
                        val_logits=val_logits, val_labels=yva.numpy(),
                        test_logits=test_logits, test_labels=yte.numpy(), train_idx=sub)
    result = dict(name=name, dataset=a.dataset, model=a.model, init=a.init, aug=bool(a.aug),
                  fraction=a.fraction, seed=a.seed, size=a.size, n_train=int(len(sub)),
                  n_val=int(len(yva)), val_fraction=a.val_fraction,
                  steps=steps, batch_size=bs, lr=a.lr, wd=a.wd, warmup=a.warmup,
                  best_step=best_step, best_val_auc=best_auc,
                  minutes=round((time.time() - t0) / 60, 2),
                  **{f"test_{k}": v for k, v in test_m.items()})
    with open(out_json, "w") as f:  # written last: its existence means the run finished
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
