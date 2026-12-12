"""
Local web demo for the trained models.

    pip install --no-cache-dir "gradio>=4"
    python app.py          # then open http://localhost:7860

Pick a dataset and a trained model, then test it on a test-set image or on your own file
(2D: .png/.jpg, 3D: .npy volume). Shows the prediction, raw vs. calibrated confidence,
and a Grad-CAM heatmap. Uses the models saved by the sweep (seed 0, 5% and 100% data).

Research demo only, not for medical diagnosis.
"""
import glob
import json
import os
import random
from functools import lru_cache

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import cm
from medmnist import INFO
from PIL import Image

from calibration import fit_temperature, softmax
from gradcam import GradCAM
from train import DATASETS_3D, NORM, build_model, load_split, prep

RESULT_DIRS = ["./results", "./results_res128", "./results_res224"]  # every folder with saved models
DATA = "./data"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
ORDER = ["pathmnist", "octmnist", "tissuemnist", "bloodmnist",
         "vesselmnist3d", "synapsemnist3d", "organmnist3d"]
DESC = {
    "pathmnist": "Colon pathology, 9 tissue types",
    "octmnist": "Retinal OCT, 4 classes",
    "tissuemnist": "Kidney cortex cells, 8 types",
    "bloodmnist": "Blood cells, 8 types",
    "vesselmnist3d": "3D brain vessels, aneurysm vs. normal",
    "synapsemnist3d": "3D synapses, excitatory vs. inhibitory",
    "organmnist3d": "3D abdominal CT, 11 organs",
}
TEST_SRC, UPLOAD_SRC = "Test-set image", "Upload my own file"


# ----------------------------------------------------------------------------- discovery and caching
def find_models():
    found = {}
    for folder in RESULT_DIRS:
        for pt in sorted(glob.glob(os.path.join(folder, "models", "*.pt"))):
            name = os.path.basename(pt)[:-3]
            jf = os.path.join(folder, name + ".json")
            if not os.path.exists(jf):
                continue
            r = json.load(open(jf))
            r["_dir"] = folder
            label = (f"{r['model']} | {r['init']}{' + aug' if r['aug'] else ''} | "
                     f"{r['fraction'] * 100:g}% data | {r['size']} px (test AUC {r['test_auc']:.3f})")
            found.setdefault(r["dataset"], {})[label] = r
    return found


MODELS = find_models()
_loaded = {}


def get_model(r):
    key = (r["_dir"], r["name"])
    if key not in _loaded:
        n_cls = len(INFO[r["dataset"]]["label"])
        model, norm = build_model(r["model"], "scratch", n_cls)  # weights come from the checkpoint
        model.load_state_dict(torch.load(os.path.join(r["_dir"], "models", r["name"] + ".pt"), map_location="cpu"))
        model.to(DEV).eval()
        is3d = r["dataset"] in DATASETS_3D
        shape = (1, 3) + (1,) * (3 if is3d else 2)
        d = np.load(os.path.join(r["_dir"], r["name"] + ".npz"))
        _loaded[key] = dict(
            model=model,
            cam=GradCAM(model, model.layer3),
            mean=torch.tensor(NORM[norm][0], device=DEV).view(shape),
            std=torch.tensor(NORM[norm][1], device=DEV).view(shape),
            T=fit_temperature(d["val_logits"], d["val_labels"]),
        )
    return _loaded[key]


@lru_cache(maxsize=4)
def test_data(dataset, size):
    x, y, scale, _ = load_split(dataset, "test", size, DATA)
    return x, y, scale


# ----------------------------------------------------------------------------- input handling
def load_upload(path, dataset, size):
    if dataset in DATASETS_3D:
        if not path.lower().endswith(".npy"):
            raise gr.Error("3D datasets need a .npy volume with shape (D, H, W).")
        arr = np.squeeze(np.load(path)).astype(np.float32)
        if arr.ndim != 3:
            raise gr.Error(f"Expected a 3D volume (D, H, W), got shape {arr.shape}.")
        scale = 255.0 if arr.max() > 1.0 else 1.0
        t = torch.from_numpy(arr)[None, None]
        t = F.interpolate(t, size=(size,) * 3, mode="trilinear", align_corners=False)[0]
        return t, scale
    rgb = INFO[dataset]["n_channels"] == 3
    img = Image.open(path).convert("RGB" if rgb else "L").resize((size, size), Image.BILINEAR)
    t = torch.from_numpy(np.array(img))
    t = t.permute(2, 0, 1) if rgb else t.unsqueeze(0)
    return t.contiguous(), 255.0


def to_rgb(x_raw, scale, is3d, s):
    x = x_raw.float().numpy() / scale
    if is3d:
        img = x[0, s]
    else:
        img = x.transpose(1, 2, 0) if x.shape[0] == 3 else x[0]
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    return np.clip(img, 0, 1)


def upscale(a, size=320):
    return np.array(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((size, size), Image.NEAREST))


# ----------------------------------------------------------------------------- inference
def analyze(r, x_raw, scale, true_c, slice_idx):
    m = get_model(r)
    ds = r["dataset"]
    is3d = ds in DATASETS_3D
    x = prep(x_raw[None].to(DEV), scale, m["mean"], m["std"])
    with torch.no_grad():
        logits = m["model"](x).float().cpu().numpy()
    pred = int(logits.argmax(1)[0])
    cams, _ = m["cam"](x, torch.tensor([pred], device=DEV))
    p_raw, p_cal = softmax(logits)[0], softmax(logits / m["T"])[0]
    names = INFO[ds]["label"]

    s = min(int(slice_idx), x_raw.shape[1] - 1) if is3d else None
    img = to_rgb(x_raw, scale, is3d, s)
    cam = cams[0][s] if is3d else cams[0]
    overlay = 0.6 * img + 0.4 * cm.jet(cam)[..., :3]

    md = (f"**Prediction:** {names[str(pred)]}\n\n"
          f"**Confidence:** {p_raw[pred]:.1%} raw → {p_cal[pred]:.1%} after temperature scaling "
          f"(T = {m['T']:.2f})\n\n")
    if true_c is not None:
        md += f"**True label:** {names[str(true_c)]} {'✅ correct' if pred == true_c else '❌ wrong'}\n\n"
    md += (f"**Model:** {r['model']}, {r['init']}{' + aug' if r['aug'] else ''}, trained on "
           f"{r['n_train']} images ({r['fraction'] * 100:g}% of the training set)\n\n"
           f"**Test-set performance:** ACC {r['test_acc']:.3f} · AUC {r['test_auc']:.3f} · "
           f"F1 {r['test_f1']:.3f} · ECE {r['test_ece']:.3f}\n\n"
           + (f"*Showing axial slice {s}.*\n\n" if is3d else "")
           + "*Research demo only, not for medical diagnosis.*")
    label = {names[str(i)]: float(p) for i, p in enumerate(p_cal)}
    return upscale(img), upscale(overlay), label, md


def run(dataset, model_label, source, index, file, slice_idx):
    if not dataset or not model_label:
        raise gr.Error("Choose a dataset and a model first.")
    r = MODELS[dataset][model_label]
    if source == TEST_SRC:
        x, y, scale = test_data(dataset, r["size"])
        i = int(index or 0) % len(y)
        x_raw, true_c = x[i], int(y[i])
    else:
        if file is None:
            raise gr.Error("Upload a file first.")
        x_raw, scale = load_upload(file, dataset, r["size"])
        true_c = None
    return analyze(r, x_raw, scale, true_c, slice_idx)


def on_dataset(ds):
    labels = list(MODELS.get(ds, {}))
    default = next((l for l in labels if "pretrained" in l and "+ aug" not in l and "| 100% " in l),
                   labels[0] if labels else None)
    size = MODELS[ds][labels[0]]["size"] if labels else 64
    return (gr.update(choices=labels, value=default),
            gr.update(visible=ds in DATASETS_3D, maximum=size - 1, value=size // 2))


def random_index(ds):
    if not ds or ds not in MODELS:
        return 0, TEST_SRC
    size = next(iter(MODELS[ds].values()))["size"]
    return random.randrange(len(test_data(ds, size)[1])), TEST_SRC


# ----------------------------------------------------------------------------- UI
def build_ui():
    datasets = [d for d in ORDER if d in MODELS]
    with gr.Blocks(title="MedMNIST model explorer") as demo:
        gr.Markdown("# MedMNIST model explorer\n"
                    "Test models trained with different amounts of labeled data, with and without "
                    "pretraining. ⚠️ *Research demo only, not for medical diagnosis.*")
        with gr.Row():
            with gr.Column(scale=1):
                dataset = gr.Dropdown(choices=[(f"{DESC.get(d, d)} ({d})", d) for d in datasets],
                                      value=datasets[0], label="Dataset")
                model = gr.Dropdown(label="Trained model")
                source = gr.Radio([TEST_SRC, UPLOAD_SRC], value=TEST_SRC, label="Input")
                index = gr.Number(value=0, precision=0, label="Test image index")
                rand_btn = gr.Button("🎲 Random test image")
                file = gr.File(label="Your file (2D: .png/.jpg, 3D: .npy volume)", type="filepath",
                               file_types=[".png", ".jpg", ".jpeg", ".npy"])
                slice_idx = gr.Slider(0, 63, value=32, step=1, label="3D slice", visible=False)
                run_btn = gr.Button("Run", variant="primary")
            with gr.Column(scale=2):
                with gr.Row():
                    img_out = gr.Image(label="Input")
                    cam_out = gr.Image(label="Grad-CAM: where the model looks")
                label_out = gr.Label(num_top_classes=4, label="Calibrated prediction")
                info_out = gr.Markdown()

        inputs = [dataset, model, source, index, file, slice_idx]
        outputs = [img_out, cam_out, label_out, info_out]
        dataset.change(on_dataset, [dataset], [model, slice_idx])
        demo.load(on_dataset, [dataset], [model, slice_idx])
        run_btn.click(run, inputs, outputs)
        rand_btn.click(random_index, [dataset], [index, source]).then(run, inputs, outputs)
        slice_idx.release(run, inputs, outputs)
    return demo


if __name__ == "__main__":
    if not MODELS:
        raise SystemExit("No saved models found in results/models/. Run the sweep first.")
    build_ui().queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", server_port=7860)
