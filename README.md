# DR Screening: Explainable Decision Support with Verified Reports

BS Data Science Final Year Project, Institute of Management Sciences, Peshawar (session 2023–2027).
Team: Mehran Zaman, Ali Hamza, Nangyal Khan. Supervisor: Mr. Amir Khan.

A fundus photo goes in. Out come:
- a diabetic retinopathy (DR) grade from 0 to 4, or *"refer to specialist"* when the model is unsure;
- a Grad-CAM heatmap of where the model looked;
- a short report that has been checked for unsupported claims, as a PDF.

> **Research prototype, not a medical device.** It must not be used to diagnose patients.

## Results so far (held-out test sets)
| Model | APTOS test QWK | Messidor-2 test QWK | IDRiD test QWK | Messidor-2 referable sensitivity |
|---|---|---|---|---|
| v01 EfficientNet-B3, trained on APTOS only | 0.884 | 0.646 | 0.607 | 43.5% |
| **v02 EfficientNet-B3, trained on all three sources** ★ | **0.898** | **0.831** | **0.687** | **81.7%** |

- **Refer when unsure** (v02, after temperature scaling): about 66% of images are graded automatically. Accuracy on those images is 93.3% on APTOS and 86.4% on Messidor-2.
- **Grad-CAM vs expert lesion masks** (81 IDRiD images): the heatmap puts 2.2× more heat on lesions than chance. Its hottest point lands on a lesion in 73% of images (35% by chance).

All numbers are in [experiments/EXPERIMENTS.md](experiments/EXPERIMENTS.md), and the full write-up is in [docs/THESIS_LOG.md](docs/THESIS_LOG.md).

## Folder layout
```
dr-screening/
├── docs/            roadmap and thesis log
├── src/             shared code, used on Kaggle and locally
│   ├── preprocess.py    crop → CLAHE → Ben Graham → 512×512
│   ├── data.py          dataset class and augmentations
│   ├── metrics.py       QWK, AUC, sensitivity, ... (no torch needed)
│   ├── xai_metrics.py   Grad-CAM vs lesion-mask scores
│   └── splits/          fixed patient-grouped Messidor-2 split
├── kaggle/          notebooks run on Kaggle GPUs (.ipynb + .py source)
│   ├── 01_prepare_data      preprocessing of APTOS, Messidor-2, IDRiD
│   ├── 02_train_effnet      EfficientNet-B3 training (v01, v02)
│   ├── 03_train_retfound    RETFound ViT-L fine-tuning (v03)
│   └── 04_gradcam_lesions   Grad-CAM lesion check
├── tools/           laptop scripts: calibration + referral, split, figures
├── experiments/     one versioned folder per training run (never overwritten)
└── results/         calibration, Grad-CAM and thesis figures/tables
```

## How to run
1. **Training (Kaggle, free GPU):** upload `src/` as a Kaggle dataset. Then import the notebooks in `kaggle/` in order (01 → 02 → 04). See [docs/ROADMAP.md](docs/ROADMAP.md) for the exact steps.
2. **Calibration and referral (laptop, CPU):**
   ```
   pip install -r requirements.txt
   python tools/calibrate_and_refer.py v02_effnetb3_multisource
   ```

Trained model weights (`*.pth`, about 43 MB each) are not stored in this repository.

## Data
No images are included in this repository. Get the datasets from their official sources:
- **APTOS 2019 Blindness Detection**: Kaggle competition, academic non-commercial use.
- **Messidor-2**: the Messidor program partners (licence required). Grades from Krause et al. (2018). The images are "kindly provided by the Messidor program partners".
- **IDRiD** (Porwal et al., 2018): CC BY 4.0. The Grad-CAM example figure shows IDRiD images.

Only image file names, labels, split assignments and our model's predictions are shared here.
