# Roadmap: Exact Steps

**How it works:** heavy work (training, big experiments) runs on **Kaggle**. You download the trained model files to the **laptop**, where the web app, analysis and demo run.

```
 KAGGLE (GPU)                               LAPTOP (CPU)
 ───────────                               ────────────
 Step 2  Prepare data  ──┐
 Step 3  Train EfficientNet ─┐             Step 5  Calibration + rejection curve
 Step 4  Train RETFound ─────┼─ download ─▶ Step 7  Report writer + critic (Ollama)
 Step 6  Grad-CAM check  ────┘  .pth/.npz  Step 8  Web app + PDF
                                           Step 9  Testing, thesis, demo
```

Each step has a **Done when** line. Don't move on until it's true.
Only Steps 0–3 are written out in detail for now. Each later step gets its own guide when we reach it.

---

## Step 0: Setup (week 1)  `status: Kaggle DONE (account najeebafridy, phone verified, APTOS rules accepted)`

**Accounts (all free). Each of the 3 members does the first one:**
1. **Kaggle:** create an account → Settings → **verify phone number** (without it you get no GPU or internet).
2. Join the APTOS competition: open kaggle.com/c/aptos2019-blindness-detection → **Late Submission / I Understand and Accept**.
3. **Messidor-2:** fill the form at adcis.net/en/third-party/messidor2 (one member is enough). Approval takes a few days.
4. **IDRiD:** create an IEEE DataPort account → search "IDRiD" → download *A. Segmentation* and *B. Disease Grading* (CC-BY 4.0).
5. **Hugging Face:** create an account → open `google/medgemma-1.5-4b-it` and `YukunZhou/RETFound_mae_meh` → accept/request access.

**Laptop (one-time):**
The Python 3.11 environment `.venv` is **already created** in `D:\FYP\dr-screening`. Just install the libraries (about 1 GB, one time):
```bash
cd D:\FYP\dr-screening
.venv\Scripts\activate
pip install -r requirements.txt
```
- Install **Git** and **Node.js LTS** (needed in Step 8).

**Done when:** all of you can open a Kaggle notebook with *GPU T4* switched on, and the Messidor-2/IDRiD requests are sent.

---

## Step 1: Put the code and data on Kaggle (week 1–2)  `status: DONE except the Messidor-2 form` (dr-src = kaggle.com/datasets/najeebafridy/dr-src, private)

Kaggle can't see your laptop, so we upload the code and the extra datasets **as private Kaggle Datasets**.

**No downloading needed** (slow internet). Every dataset is already on Kaggle and gets attached straight to the notebook:

| Data | Kaggle "Add Input" name | Notes |
|---|---|---|
| APTOS 2019 | `aptos2019-blindness-detection` (competition) | Rules accepted ✅ |
| IDRiD (all parts + lesion masks) | `aaryapatel98/indian-diabetic-retinopathy-image-dataset` | Full copy, CC BY 4.0: allowed to share |
| Messidor-2 images | `xyaustin/messidor2` | Unofficial copy, see the note below |
| Messidor-2 grades | `google-brain/messidor2-dr-grades` | The labels (8 kB) |

The only upload is the **code**: kaggle.com → *Datasets* → *New Dataset* → name it **`dr-src`** → drag in the `src/` folder → Private → Create. That's 3 tiny files.
*Whenever `src/` changes, open the dataset → "New Version" → upload again.*

> **Messidor-2 licence note:** the official licence forbids redistribution, so Kaggle copies are unofficial. Still submit the official adcis.net form (it's free) and cite Messidor as its page asks. That keeps the use honest and lets you write "obtained under the Messidor-2 research licence" in the thesis. Use the Kaggle copy for convenience.

**Done when:** `dr-src` exists under *Your Work*, and the Messidor-2 form is submitted.

---

## Step 2: Prepare data on Kaggle (week 2)  `status: DONE` (data_v2, 9 Nov 2026)

Notebook: **`kaggle/01_prepare_data.ipynb`**

1. Kaggle → *Code* → *New Notebook* → *File → Import Notebook* → pick `01_prepare_data.ipynb`.
2. Right panel: **Add Input** → add `aptos2019-blindness-detection`, `dr-src`, and the 3 Kaggle datasets from the Step 1 table.
   Settings: Accelerator **None** (CPU is enough), Internet **On**.
3. Click **Save Version → Save & Run All**. It runs in the background (about 20–40 min).

What it does: crops each retina, enhances it (CLAHE + Ben Graham), resizes it to 512×512, and writes:
- `processed/<dataset>/*.png`: model-ready images
- `processed/labels.csv`: one row per image (`dataset, image, label, split`)
- `processed/idrid_masks/`: lesion masks aligned to the processed images (for Step 6)
- a few sample images so you can eyeball the preprocessing

APTOS is split **70% train / 15% val / 15% test** (stratified, seed 42). That split is fixed for the whole project.

**Done when:** the run finishes, and the notebook's output shows a `labels.csv` and a grid of preprocessed retinas that look sensible.

---

## Step 3: Train Model 1, EfficientNet-B3 (month 2)  `status: DONE` (v01, val QWK 0.890, APTOS test 0.884)

Notebook: **`kaggle/02_train_effnet.ipynb`**

1. Import the notebook. **Add Input** → *Notebooks* → your `01-prepare-data` notebook (its output), plus `dr-src`.
   Settings: Accelerator **GPU T4 ×2**, Internet **On**.
2. **Save Version → Save & Run All**. Expect roughly 1–3 hours.
3. When it's done: open the version → *Output* → download:
   - `effnet_b3.pth` (the trained model)
   - `logits_*.npz` (the model's raw outputs on every test set)
   - `history.csv`, `cm_*.png`
4. Put them in `D:\FYP\dr-screening\models\effnet_b3\` on the laptop.

**Done when:** the printed **validation QWK is ≥ 0.85** (0.88–0.92 is normal), and the files are on the laptop.

> Why save "logits"? Every later experiment (calibration, rejection curve, ensemble, tables) needs only these numbers, so they run on the laptop in seconds without re-running the model.

---

## Step 3b: v02, multi-source training (month 2–3)  `status: DONE 27 Dec 2026`: Messidor-2-test 0.646 → 0.831, IDRiD-test 0.607 → 0.687, APTOS-test 0.898. v02 is ★.

**Why:** v01 does well on APTOS (0.88) but drops on other hospitals' images: Messidor-2 0.62. Training on images from all three sources should teach the model to ignore camera and clinic differences.

**What changes (only this):** the training data. v02 trains on APTOS-train (2,563) + IDRiD-train (413) + Messidor-2-train (930), so 3,906 images. Everything else is the same as v01.

**The Messidor-2 split** is fixed in `src/splits/messidor2_split_v2.csv` (made by `python tools/make_split_v2.py`):
- 930 train / 275 val / 539 test images.
- Both eyes of one patient always land in the same part.
- Messidor-2-test and IDRiD-test (103) are never used for training or for choosing the model.

**Steps:**
1. **Update `dr-src` on Kaggle:** open the dataset → *New Version* → upload the whole `src/` folder again. It now holds `metrics.py` and `splits/messidor2_split_v2.csv`.
2. Open your `02-train-effnet` notebook → *File → Import Notebook* → pick the new `kaggle/02_train_effnet.ipynb` (replaces the code). Inputs stay the same: `dr-src` + `01-prepare-data` output. GPU T4 ×2.
3. Check the top cell says `RUN = "v02_effnetb3_multisource"`.
4. **Save Version → Save & Run All** (about 3 h; the data is 50% bigger than v01).
5. Check the first log lines: `train images per source: {'aptos': 2563, 'messidor2': 930, 'idrid': 413}`.
6. Download `v02_effnetb3_multisource.zip` from *Output* → unzip into `experiments/v02_effnetb3_multisource/`. Then tell Claude, who fills the registry row and THESIS_LOG.

**Done when:** the run finishes and its Messidor-2-test QWK can be compared with v01 on the same images (v01: **0.646**; IDRiD-test **0.607**; APTOS-test **0.884**, in `results/tables/v01_on_split_v2.csv`).
**Success means:** Messidor-2-test and IDRiD-test go up clearly, while APTOS-test stays at about 0.88.

## Step 4: Train Model 2, RETFound (month 3) = v03  `status: READY TO RUN` (start after v02 finishes: Kaggle gives you one GPU session at a time)
Notebook: **`kaggle/03_train_retfound.ipynb`**. It uses the same data, split and evaluation as v02. **Only the model changes**: RETFound (ViT-Large, pre-trained on about 900k retina photos) at 224 px.

**One-time setup (5 min):**
1. huggingface.co → log in → open `YukunZhou/RETFound_mae_meh` → **accept the terms**. Access can take a few hours, so do this now.
2. huggingface.co → *Settings → Access Tokens → Create new token* → type **Read** → copy it.

**Run:**
1. Kaggle → *Code → New Notebook → File → Import Notebook* → `03_train_retfound.ipynb`.
2. **Add Input:** `dr-src` (the latest version, with the split file) + *Notebooks → 01-prepare-data*.
3. *Add-ons → Secrets → Add secret*: label **`HF_TOKEN`**, value = your token, and tick it so the notebook can read it. Never paste the token into a code cell.
4. Settings: **GPU T4 ×2**, Internet **On**. Then **Save Version → Save & Run All** (about 3–5 h, 30 epochs).
5. In the first minutes, check the log line `RETFound checkpoint: ... | missing: ['head.weight', 'head.bias', 'fc_norm.weight', 'fc_norm.bias']`. If you see that, the weights loaded correctly.
6. Download **`v03_retfound_multisource.zip`** (small, with no weights) → unzip into `experiments/v03_retfound_multisource/`. The 0.6 GB `model/retfound_best.pth` is downloaded **only if v03 wins**.

**Done when:** v03 is in the registry. **Table 1** compares v01, v02 and v03 on APTOS-test, Messidor-2-test and IDRiD-test, and calibration has been re-run on each (`tools/calibrate_and_refer.py`).

## Step 5: Calibration + "refer when unsure" (month 4, laptop)  `status: TOOL DONE, run on v01` (re-run on the best model when v02/v03 finish)
Run: `python tools/calibrate_and_refer.py <experiment>`, which takes seconds on the laptop and needs only the saved logits.
- It fits the temperature T on the validation logits.
- It reports ECE, NLL and Brier score before and after.
- It picks the referral threshold tau on validation: the lowest tau whose auto-graded images reach 90% accuracy.
- It draws the risk-coverage curves.
- It writes `results/calibration/<experiment>/`. The file `calibration.json` there (T, tau) is what the web app will read.
Temperature scaling, ECE before/after, the rejection curve, fix the threshold → **Table 3**: the headline result. Plus a quick Gradio demo for your supervisor.

## Step 6: Grad-CAM + lesion check (month 5, Kaggle)  `status: DONE on v02, 27 Dec 2026`: energy ratio 2.22× (random 1×), pointing game 73% (random 35%), pixel AUC 0.72. Results in `results/gradcam/v02_effnetb3_multisource/`. Still open: the IDRiD overlap check; re-run on v03 once trained.
Notebook: **`kaggle/04_gradcam_lesions.ipynb`**. It explains one trained model on the **81 IDRiD images that have expert lesion masks**, and measures whether the heatmap lands on real lesions → **Table 4**.

**Run** (5–10 min; GPU T4 ×1, Internet On):
1. **Add Input:** `dr-src` (the latest version: it must contain `xai_metrics.py`) + *01-prepare-data* output + the output of the training notebook to explain. That is `02-train-effnet` in the version that made v01 (later, the winning model).
2. In the second code cell, set `EXP` and `CKPT_NAME`. The defaults explain v01: `v01_effnetb3_baseline` / `effnet_b3_best.pth`.
3. **Save & Run All** → download `gradcam_<EXP>.zip` → unzip into `results/gradcam/<EXP>/`.

**What it measures** (each score also has its "random" value):
- **Energy ratio:** how many times more heat lies on lesions than a random map would put there.
- **Top-10% precision/recall:** how well the hottest 10% of the retina matches the lesions.
- **Pointing game:** whether the single hottest pixel lands within 15 px of a lesion.
- **Pixel AUC.**
- **Controls:** a flat random map, and a *shuffled* control where each heatmap is scored against another image's lesions.

**Done when:** Table 4 shows Grad-CAM clearly above both controls (or we report honestly that it isn't), with example figures, for v01 now and for the final model later.

## Step 7: Report writer + critic (month 5–6)  `status: guide coming`
MedGemma through Ollama writes the report from the model's JSON. The critic (rules + LLM) flags unsupported claims. Experiment: plain vs. verified, plus injected errors to measure the critic → **Table 5**.

## Step 8: Web app + PDF (month 6, laptop)  `status: guide coming`
FastAPI backend + React frontend: upload → grade/refer → heatmap → verified report → PDF download. SQLite audit log.

## Step 9: Testing, thesis, demo (month 7)  `status: guide coming`

---

## Rules we follow throughout
- **One code base (`src/`)** is used on both Kaggle and the laptop, so preprocessing is identical in training and in the app.
- **The fixed split and seed (42)** never change after Step 2.
- **Never tune anything on the test sets.** Tune on val; APTOS-test, Messidor-2 and IDRiD are touched only for final numbers.
- **Every result goes in `results/`** as a CSV + PNG. The thesis tables come straight from there.
