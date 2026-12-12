# Few Labels, New Hospitals

Code for the paper **"Few Labels, New Hospitals: Pretraining, Generalization and Calibration in Label-Scarce 2D and 3D Medical Image Classification"** (Ranjith Chodavarapu, Kent State University; submitted to *Machine Learning for Biomedical Imaging*, MELBA).

The study trains 1,512 models on seven MedMNIST v2 datasets to measure how pretraining (ImageNet, Kinetics-400, MedicalNet) affects label efficiency (1–100% of the training labels), cross-center generalization (PathMNIST external test set), and calibration (ECE, NLL, temperature scaling). It also includes Grad-CAM visualizations and a local Gradio demo.

> **Research use only.** MedMNIST is not intended for clinical use, and nothing here is a medical device.

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.10+, PyTorch 2.5.1, torchvision 0.20.1, timm 1.0.31, MedMNIST 3.0.2, scikit-learn 1.8.0, on one NVIDIA H100. Datasets download automatically into `./data` on first use. Pretrained weights come from torchvision (ImageNet, Kinetics-400), timm (DeiT-Small) and the Hugging Face Hub (`TencentMedicalNet/MedicalNet-Resnet18`). After the first download you can run offline with `export HF_HUB_OFFLINE=1`.

## Datasets and models

| | Datasets | Models |
|---|---|---|
| 2D (64 px; 128/224 px extras) | PathMNIST, OCTMNIST, TissueMNIST, BloodMNIST | ResNet-18 (scratch / ImageNet / ImageNet + aug), DeiT-Small |
| 3D (64³) | VesselMNIST3D, SynapseMNIST3D, OrganMNIST3D | R3D-18 (Kinetics-400), inflated ResNet-18 (ImageNet), MedicalNet ResNet-18 (Med3D) |

Label fractions: 1, 5, 10, 25, 50, 100%. Seeds: 3 (2D), 5 (3D). Subsets are stratified and depend only on the seed, so every condition sees the same images for the same seed (paired comparisons).

## Reproducing the paper

```bash
# 0. sanity check
python selftest_models.py
python train.py --dataset bloodmnist --model resnet18_2d --init pretrained --fraction 1.0 --seed 0

# 1. main grid (resumable; finished runs are skipped)
python sweep.py --dry_run
python sweep.py --workers 4
python sweep_extra.py --groups seeds3d medicalnet vit --workers 4

# 2. extra experiments
python sweep_smallval.py --workers 4                       # small validation sets  -> results_smallval/
python sweep_extra.py --groups res128 --workers 4          # 128 px                 -> results_res128/
python sweep_extra.py --groups res224 --res224_datasets pathmnist octmnist bloodmnist --workers 2   # 224 px -> results_res224/

# 3. analysis (CPU)
python analyze.py
python analyze.py --results results_res128 --tag _res128
python stats.py && python stats.py --metric test_ece
python calibration.py
python compare_val.py
python external_val.py
python external_val.py --results results_res128 --tag _res128
python external_val.py --results results_res224 --tag _res224
python gradcam.py --dataset pathmnist
python make_paper_figures.py     # paper_figures/ and paper_tables/
```

Each run writes `<run>.json` (metrics) and `<run>.npz` (validation/test logits) to its results folder; `--save_model 1` also saves the best checkpoint to `<results>/models/`.

## Interactive demo

```bash
python export_test_images.py --dataset bloodmnist     # a few official test images to try
python app.py                                         # opens a local Gradio page
```

The demo loads every checkpoint found in `results*/models/` and shows the predicted class probabilities and a Grad-CAM map.

### Trained checkpoints

Selected checkpoints (81 models, about 6 GB) are on the Hugging Face Hub, together with each run's metrics (`.json`) and logits (`.npz`), which the demo also reads:
https://huggingface.co/Ranjusri/medmnist-label-efficiency-models

| Folder | Contents | Models |
|---|---|---|
| `results/` | seed 0, 64 px (64³ in 3D), 5% and 100% of the labels: ResNet-18 (scratch / ImageNet / ImageNet + aug) on the four 2D datasets; R3D-18 (scratch / Kinetics) and inflated ResNet-18 (scratch / ImageNet / ImageNet + aug) on the three 3D datasets | 54 |
| `results_res224/` | seed 0, 224 px, 1%, 10% and 100% of the labels: ResNet-18 (scratch / ImageNet / ImageNet + aug) on PathMNIST, OCTMNIST and BloodMNIST | 27 |

DeiT-Small and MedicalNet checkpoints were not saved. To run the demo with them, download into the project folder and start the app:

```bash
huggingface-cli download Ranjusri/medmnist-label-efficiency-models --local-dir .
python app.py
```

## Citation

```bibtex
@article{chodavarapu2027fewlabels,
  title   = {Few Labels, New Hospitals: Pretraining, Generalization and Calibration in Label-Scarce 2D and 3D Medical Image Classification},
  author  = {Chodavarapu, Ranjith},
  journal = {Machine Learning for Biomedical Imaging (under review)},
  year    = {2027}
}
```

Please also cite MedMNIST v2 (Yang et al., *Scientific Data*, 2023) and the original sources of each dataset.

## License

Code: MIT (see `LICENSE`). MedMNIST data: CC BY 4.0. Pretrained weights keep the licenses of their original sources.
