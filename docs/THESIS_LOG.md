# Thesis Log: everything that was done, why, and what came out

> One entry per step, written as the work happens. Each entry says **what** was done, **why** (the justification examiners ask for), **results** (exact numbers) and **figures/tables** (file paths in `results/`).
> When the university thesis guide arrives, this log gets mapped onto its chapter structure.

**Chapter mapping** (IMSciences LaTeX template v4.1 + BS DS FYP handbook, in `D:\FYP\Thesis\`):
| Template chapter (words) | Comes from this log | Needed by |
|---|---|---|
| Abstract (200–300) | written last | final |
| 1 Introduction (2,000–3,000): overview, motivation, vision, scope, problem statement, objectives, tools, glossary | proposal + §0 tools | **FYP-1 mid-term (wk 11)** |
| 2 Background Study (4,000–5,000): related work, comparison table, limitations | literature notes (to write) | **FYP-1 mid-term** |
| 3 System Requirements, Architecture & Design (1,000–1,500): flow chart, use cases, SRS, SSD, test plan | pipeline diagram, §8 app design | FYP-1 final (wk 16) |
| 4 Implementation (2,500–3,500): dataset, preprocessing, split, libraries, hardware, model training, fine-tuning, metrics | §0, §1, §2, §3–§7 setups | mid-term: dataset/preprocessing/split/libraries/hardware; final: model + fine-tuning |
| 5 Results & Discussions (2,500–3,000) | results blocks + `results/` figures and tables | FYP-2 mid (wk 12) |
| 6 Conclusion (250–300) + limitations | "Limitations" list | FYP-2 mid |
| Appendix | source code, extra tables | FYP-2 mid |

**Format rules to remember:** IEEE citations; figure captions *below*, table captions *above*, numbered per chapter (Figure 4.1); Times New Roman 12 pt, 1.5 spacing; 12k–16k words in total. (The template uses Computer Modern by default; switch it to Times when filling it in.)

---

## §0 Environment and setup  *(9 Nov 2026)*

**Compute decision.** Training runs on **Kaggle Notebooks** (free NVIDIA T4 GPU, 30 GPU-h/week). The development laptop (AMD Ryzen 5 3500U, integrated Radeon Vega 8, 14 GB RAM) has no CUDA-capable GPU, so it is used only for analysis, the web application and the demo.
*Why Kaggle over Colab:* a fixed, known weekly quota; runs continue in the background ("Save & Run All") without the browser open; APTOS 2019 is hosted on Kaggle and attaches without downloading; outputs are saved with each version.

**Accounts.** Kaggle account `najeebafridy` (phone-verified). APTOS 2019 competition rules accepted. Messidor-2 licence request submitted to ADCIS (9 Nov 2026).

**Code organisation.** One shared code package (`src/`) is used both for training on Kaggle and for inference in the web app. This guarantees that preprocessing at deployment is identical to preprocessing at training time; a mismatch between the two is a common silent cause of accuracy loss. On Kaggle the package is attached as the private dataset `najeebafridy/dr-src`.

**Reproducibility.** A fixed random seed (42) is used for data splits and training. Every notebook version on Kaggle is saved with its inputs, code and outputs.

---

## §1 Datasets  *(9 Nov 2026)*

| Dataset | Images used | Labels | Role | Source used | Licence |
|---|---|---|---|---|---|
| APTOS 2019 | 3,662 | ICDR grade 0–4 | train / val / test (70/15/15, stratified, seed 42) | Kaggle competition `aptos2019-blindness-detection` | Competition rules: non-commercial & academic research |
| Messidor-2 | 1,748 (minus ungradable) | Adjudicated ICDR grades (Krause et al., 2018) | External test | Images: Kaggle `xyaustin/messidor2`; grades: `google-brain/messidor2-dr-grades` | Research/education use; official licence requested from ADCIS |
| IDRiD, grading | 516 | ICDR grade 0–4 | 2nd external test | Kaggle `aaryapatel98/indian-diabetic-retinopathy-image-dataset` | CC BY 4.0 |
| IDRiD, segmentation | 81 | Pixel masks: MA, HE, EX, SE, OD | Grad-CAM validation | same | CC BY 4.0 |

**Why these datasets.** APTOS: a large, multi-clinic Indian dataset with many public baselines. Messidor-2: a different country (France), camera and population, so it tests generalisation rather than memorisation. IDRiD: the only common DR dataset with pixel-level lesion masks, which lets us *measure* whether heatmaps land on real lesions.

**Notes for the thesis.**
- Messidor-2 itself has no official DR labels. The adjudicated grades come from a panel of retina specialists (Krause et al., 2018). Cite this.
- IDRiD lesion masks exist for only 81 images, so the explainability evaluation rests on 81 images.
- Acknowledgement text required by Messidor: *"Kindly provided by the Messidor program partners (see https://www.adcis.net/en/third-party/messidor/)."* Cite Decencière et al. (2014) and Abràmoff et al. (2013).

**Data matching (notebook 01, version 1, 9 Nov 2026):** APTOS 3,662 images; Messidor-2 **1,744 of 1,744** graded images matched to image files (the 4 ungradable images have no grade and are excluded); IDRiD grading 516 images.

**Data-quality issue found and fixed (notebook 01, v1 → v2).** Version 1 produced only 413 IDRiD grading images instead of 516. Cause: IDRiD's training and testing folders **reuse the same file names** (`IDRiD_001.jpg` exists in both), so the 103 test images collided with training images of the same name, and some test labels were paired with the wrong image. Fix: images are looked up inside their own part, and output files are prefixed (`train_IDRiD_001`, `test_IDRiD_001`). *Thesis point (Implementation / data validation):* checking per-split counts against the dataset documentation caught a silent label-image mismatch before any training was done.

**Version 1 class counts (APTOS and Messidor-2 correct; IDRiD superseded by v2):**
| dataset / split | G0 | G1 | G2 | G3 | G4 | total |
|---|---|---|---|---|---|---|
| APTOS train | 1263 | 259 | 699 | 135 | 207 | 2563 |
| APTOS val | 271 | 55 | 150 | 29 | 44 | 549 |
| APTOS test | 271 | 56 | 150 | 29 | 44 | 550 |
| Messidor-2 (external) | 1017 | 270 | 347 | 75 | 35 | 1744 |

Observations for the thesis: APTOS is about 49% grade 0, and grade 3 is the rarest (about 5%), which justifies class weighting and reporting macro-F1 and per-class recall. Messidor-2 is even more skewed towards healthy/mild (58% grade 0, 2% grade 4), so its accuracy will be inflated by grade 0, and QWK/macro-F1 are the fairer comparison. The splits preserve class proportions (stratification works: val and test counts are near-identical).

Preprocessing visually checked on the sample grid (v1): retinas centred, borders removed, IDRiD's top/bottom-cut fields padded without losing retina at the sides, vessels and lesions enhanced.

**Final class counts: notebook 01 version 2 (Kaggle scriptVersionId 367330149), the data used for all training:**
| dataset / split | G0 | G1 | G2 | G3 | G4 | total |
|---|---|---|---|---|---|---|
| APTOS train | 1263 | 259 | 699 | 135 | 207 | 2563 |
| APTOS val | 271 | 55 | 150 | 29 | 44 | 549 |
| APTOS test | 271 | 56 | 150 | 29 | 44 | 550 |
| Messidor-2 (external) | 1017 | 270 | 347 | 75 | 35 | 1744 |
| IDRiD train part (external) | 134 | 20 | 136 | 74 | 49 | 413 |
| IDRiD test part (external) | 34 | 5 | 32 | 19 | 13 | 103 |
| IDRiD segmentation (lesion masks) | – | – | – | – | – | 81 |

The IDRiD test counts (34/5/32/19/13) match the official IDRiD test distribution, which confirms the fix. Preprocessing took about 15 minutes on Kaggle CPU.

**Results / figures:** sample grid → `results/figures/sample_grid.png` (download from notebook 01 output); class distribution figure produced by notebook 02.
- Class distribution per dataset → `results/tables/dataset_distribution.csv`, `results/figures/class_distribution.png`
- Sample preprocessed images → `results/figures/sample_grid.png`

---

## §2 Preprocessing  *(9 Nov 2026)*

**Pipeline** (`src/preprocess.py`), identical for training and deployment:
1. Locate the retina (pixels brighter than the black background, small specks removed).
2. Crop to the retina's bounding box.
3. **Pad to a square** (not a circular crop). Messidor-2 and IDRiD images are wider than tall, and the retina is cut off at the top and bottom; a circular crop would delete real retina at the sides.
4. Resize to 512×512.
5. **CLAHE** on the L channel of LAB colour space: raises local contrast without blowing out bright areas.
6. **Ben Graham enhancement**, `4·img − 4·GaussianBlur(img) + 128`: removes uneven illumination and highlights small lesions (technique from the winner of Kaggle DR 2015).
7. Black out everything outside the (slightly eroded) retina mask, removing the bright ring artefact at the edge.

**Design decisions.**
- Steps 1–4 are pure geometry and are stored, so **IDRiD lesion masks are transformed with exactly the same crop/pad/resize as their image** (nearest-neighbour interpolation for masks). Verified with a synthetic test: the mask centroid lands on the lesion.
- Grad-CAM heatmaps are overlaid on the *display* image (steps 1–4 only), because the enhanced image looks unnatural to clinicians.

**Ablation planned:** raw vs crop+CLAHE vs full pipeline (Table 2).

---

## §3 Model 1: EfficientNet-B3  *(done 9 Nov 2026, notebook 02 v1)*

**Setup:** `tf_efficientnet_b3.ns_jft_in1k` (ImageNet + Noisy Student pretrained), 5-class softmax head, 512×512 input, AdamW (lr 3e-4, wd 1e-4), 1 warm-up epoch + cosine decay, 20 epochs, batch 16, mixed precision, cross-entropy with label smoothing 0.05 and class weights ∝ 1/√frequency.
**Why classification, not regression:** a probability distribution over the 5 grades is required for confidence estimation and referral (§5). Regression gives a single number and no uncertainty.
**Why 1/√frequency weights:** APTOS is heavily imbalanced (about half grade 0). Full inverse weighting over-corrects and hurts the majority classes; the square root is a common middle ground.
**Model selection:** best epoch by validation QWK. Test sets are never used for any choice.

**Run:** Kaggle notebook `02-train-effnet`, version 1 "effnet_b3_run1" (scriptVersionId 367337289), started 9 Nov 2026 on 2× Tesla T4 (DataParallel). Inputs: `dr-src` v2 + output of `01-prepare-data` v2. Model size 10.7 M parameters. Class weights used (grade 0–4): 0.496, 1.095, 0.667, 1.517, 1.225.
Speed: about 6.1 min per epoch. The run took **7,625 s (2 h 7 min)** in total and finished successfully; the output is 87 MB.

**Training curve** (full table: `results/tables/effnet_b3_run1_history_from_log.csv`; the figure is `training_curves.png` in the run output):
| epoch | train loss | train QWK | val loss | val QWK | val acc |
|---|---|---|---|---|---|
| 1 | 1.397 | 0.605 | 1.329 | 0.732 | 0.712 |
| 5 | 0.797 | 0.894 | 0.918 | 0.846 | 0.789 |
| 10 | 0.546 | 0.958 | 0.977 | 0.887 | 0.811 |
| **15 (best)** | 0.412 | 0.989 | 0.974 | **0.890** | 0.832 |
| 20 | 0.380 | 0.995 | 0.970 | 0.887 | 0.836 |

Observations:
- Training loss falls steadily from 1.40 to 0.38, so the model learns.
- Validation QWK rises quickly to about 0.85 by epoch 3, then improves slowly to a plateau around 0.88–0.89 from epoch 9.
- Validation loss stops improving after about epoch 5, while training QWK approaches 1.0. This is mild overfitting in the later epochs. Choosing the best epoch by validation QWK (epoch 15) guards against it.
- Epoch 2 dropped to a val QWK of 0.56. This is a one-off dip at peak learning rate right after warm-up, and it recovered at once.

**Results (best checkpoint, epoch 15):**
| Test set | n | QWK | Accuracy | Macro-F1 | Referable AUC |
|---|---|---|---|---|---|
| APTOS val | 549 | 0.890 | 0.832 | 0.706 | 0.950 |
| **APTOS test (internal)** | 550 | **0.884** | 0.813 | 0.673 | **0.941** |
| Messidor-2 (external) | 1,744 | 0.616 | 0.640 | 0.407 | 0.761 |
| IDRiD, all 516 (external) | 516 | 0.740 | 0.502 | 0.422 | 0.919 |

Per-grade recall on APTOS test: G0 0.97, G1 0.55, G2 0.75, G3 0.45, G4 0.64.

**Discussion points for Chapter 5:**
1. *In-distribution performance is in the published range.* APTOS test QWK 0.884 and referable AUC 0.94 are comparable to single-model APTOS baselines (about 0.88–0.92 QWK).
2. *Large drop under domain shift.* On Messidor-2 the QWK falls to 0.62. The model labels most images "No DR": G0 recall is 0.96, but G1 recall is 0.13, G2 0.21 and G3 0.15. Messidor-2 comes from a different country, a different camera and a different grading protocol, and its moderate cases are subtler. This is the central motivation for:
   - confidence-based referral (§5): flag uncertain cases rather than trust them;
   - a foundation model (RETFound, §4) that is expected to generalise better.
3. *IDRiD is ranked well but graded poorly.* The referable AUC of 0.92 is high, yet accuracy is only 0.50. The model separates referable from non-referable cases, but its exact grade is off by one, mostly with too-low grades for G3/G4. Calibration and threshold tuning (§5) can address this.
4. *Grades 1 and 3 are hardest everywhere.* Both are rare, and both are boundary grades between their neighbours. This matches the literature and the class-imbalance analysis (§1).
5. Run note: PyTorch warned that the scheduler stepped before the optimiser in the first step. This happens when AMP's GradScaler skips the first step because of an inf/NaN gradient check. It is harmless and expected with mixed precision.

**Saved artefacts** (downloaded 10 Nov 2026 → `experiments/v01_effnetb3_baseline/`, the registry is in `experiments/EXPERIMENTS.md`): the best model `.pth`, `history.csv`, `train_log.txt`, `metrics.csv`, logits and predictions for each test set, classification reports, confusion matrices (raw and normalised), `training_curves.png`, `class_distribution.png` and `run_info.json`.

---

## Experiment versioning  *(10 Nov 2026)*
Every training run is stored as `experiments/vNN_<model>_<change>/` and is never overwritten. One row per run goes in `experiments/EXPERIMENTS.md`, recording what changed, all scores and which version is the best. This gives a clean audit trail for the Results chapter: each improvement can be traced to one change.

## Report writing status  *(10 Nov 2026)*
- Mid-term report draft: `D:\FYP\Thesis\midterm\` (LaTeX; Ch1 ≈ 2,450 words, Ch2 ≈ 4,500, Ch3 Methodology ≈ 3,100 including the early results). Compile on Overleaf.
- Figures are made reproducibly by `tools/make_thesis_figures.py` → `results/figures/` (system and methodology flow charts, class distribution, training curves, early results).
- Presentation material: `docs/MIDTERM_PRESENTATION.md` (slides follow the marking-form headings).

## Mid-term report revision  *(10 Dec 2026)*
- **Objectives cut from 9 to 5** (Ch1 §Objectives), by merging related ones: (1) grading model + external testing; (2) calibrated confidence + referral, measured on the cases kept; (3) Grad-CAM measured against lesions; (4) LLM report + sentence-level verification; (5) web app with PDF report. Status line now reads "Objective 1 partly complete; 2–5 next phase". Use the same numbering in the final thesis and the presentation.
- **Flowcharts restyled to look like draw.io** (`Thesis/midterm/Figures/tikz/style.tex`): draw.io default colour pairs, Helvetica, classic arrowheads, white label boxes, swimlane columns. The content and symbols (ISO 5807) are unchanged.
- **Trim pass** (backup of the earlier version in `Thesis/_backup/midterm_2026-12-10_before_trim/`): in-scope list 9→5 points, out-of-scope 6→4. Removed six papers from Ch2 (Ruamviboonsuk 2019, Dai/DeepDR 2021, Porwal IDRiD challenge 2020, Arun 2021, Thirunavukarasu 2023, Madaan/Self-Refine 2023) and the DeepDR row of the comparison table. Removed repeated text: the Ch1 "progress so far" paragraph (results live in Ch3), a duplicated motivation bullet list and vision paragraph, metric definitions in Ch2 that repeated the glossary, closing "in our project…" sentences that repeated the limitations list, the ICDR grade list in Ch3, and the Ch3 library list that repeated the Ch1 tools table. Rough word counts: Ch1 2.3k→2.1k, Ch2 4.0k→3.5k, Ch3 2.8k→2.5k. Watch the Ch2 minimum (4–5k) for the final thesis.
- **Clickable PDF**: hyperref now uses coloured links plus a bookmarks panel, so entries in the contents, figures and tables lists, cross-references and citations jump straight to their page. Rebuild with `Thesis/build.cmd`.

---

## §4 Model 2: RETFound, notebook prepared  *(24 Dec 2026)*
**Why RETFound:** it is a Vision Transformer (ViT-Large/16, about 304 M parameters) pre-trained with masked autoencoding (MAE) on a large set of unlabelled retinal photographs (Zhou et al., Nature 2023). Features learned from many cameras and clinics are expected to transfer better to new hospitals than ImageNet features, which is our main weakness (§3, §5).

**Experimental design:** v03 uses exactly the v02 data (split_v2: 3,906 training images), the same selection rule (mean of APTOS-val and Messidor-2-val QWK), the same loss (class-weighted CE, smoothing 0.05), the same augmentations and the same evaluation sets. **Only the model changes**, so v02 vs v03 isolates the effect of the foundation model.

**Fine-tuning recipe**, following the RETFound paper and adapted to Kaggle:
| Setting | Value | Note |
|---|---|---|
| Input | 224 × 224 | RETFound's pre-training size (EfficientNet used 512) |
| Weights | `YukunZhou/RETFound_mae_meh` (Hugging Face, gated) | encoder only; new 5-class head, average-pooled tokens + LayerNorm (fc_norm) |
| Optimiser | AdamW, lr 5e-3 × 16/256 = 3.1e-4, weight decay 0.05 (none on biases/norms) | |
| Layer-wise lr decay | 0.65 | each transformer block below the head learns at 0.65× the rate of the block above, protecting pre-trained features |
| Drop path | 0.2 | stochastic depth regularisation |
| Schedule | 3 warm-up epochs + cosine, 30 epochs | paper uses 50; shortened for the Kaggle 12 h limit |
| Precision | AMP fp16, 2× T4 DataParallel, batch 16 | |

**Practical details:**
- The Hugging Face token is read from a Kaggle *Secret*, never written in the notebook.
- The weights are saved in fp16 (about 0.6 GB) and left out of the result zip because of the slow internet. Logits are enough for all laptop analyses; the weights are downloaded only if v03 becomes the model used by the app.
- A load check stops the run if anything other than the new head and fc_norm is missing from the checkpoint.

## §5 Calibration and confidence-based referral, first run on v01  *(24 Dec 2026)*
Tool: `tools/calibrate_and_refer.py`, run on the laptop from the saved logits. No experiment folder is changed. Output: `results/calibration/v01_effnetb3_baseline/` (tables, `reliability.png`, `risk_coverage.png`, `calibration.json`).

**Method**
1. **Temperature scaling.** A single T divides the logits. It is fitted by minimising NLL on APTOS-val (549 images) only.
2. **Calibration metrics:** ECE (15 equal-width bins, top-label), NLL and Brier score, before and after.
3. **Referral rule:** confidence = max softmax(logits/T). If the confidence is below tau, the image is **referred to a human** instead of being graded automatically. tau is the lowest threshold that gives ≥ 90% accuracy on the kept validation images, chosen on validation only.
4. **Risk-coverage curves.** Images are rejected from least to most confident, and the accuracy and QWK on the kept images are plotted against coverage. AURC is reported (lower is better).

**Result: T = 1.062, tau = 0.647**
| Set | ECE before → after | NLL before → after | Coverage | Acc. all → kept | QWK all → kept | Referable missed while auto-graded |
|---|---|---|---|---|---|---|
| APTOS val | 0.083 → 0.091 | 0.591 → 0.590 | 83.8% | 0.832 → 0.900 | 0.890 → 0.944 | 19 of 223 |
| APTOS test | 0.047 → 0.042 | 0.592 → 0.589 | 85.5% | 0.813 → **0.864** | 0.884 → **0.908** | 24 of 223 |
| Messidor-2 | 0.113 → 0.094 | 1.156 → 1.133 | 71.7% | 0.640 → 0.722 | 0.616 → 0.683 | 132 of 457 |
| IDRiD (516) | 0.237 → 0.223 | 1.516 → 1.471 | 64.7% | 0.502 → 0.575 | 0.740 → 0.820 | 39 of 323 |

**Discussion points**
1. *v01 is already nearly calibrated in-domain.* T is close to 1. The label smoothing (0.05) used in training is known to reduce over-confidence. On APTOS-val, ECE rises slightly (0.083 → 0.091) while NLL falls. This happens because T minimises NLL, not ECE, and ECE with 15 bins over 549 images is noisy. Both numbers are reported as they are.
2. *Referral works in-domain.* Sending the 14.5% least confident APTOS-test images to a human raises the accuracy of the automatic grades from 81.3% to 86.4% and the QWK from 0.884 to 0.908. The referred images are only 51% correct, so the rule really does catch the hard cases.
3. *Referral alone does not fix domain shift.* On Messidor-2, the rule refers 28% of images and improves accuracy from 64% to 72%. But 132 referable eyes are still auto-graded as non-referable, because the model is **confidently wrong** on them. The reliability diagram shows this: on Messidor-2 and IDRiD the curve lies below the diagonal at high confidence.
4. *Extra safety rule (tested, not adopted yet).* We also tried auto-clearing an eye only when P(referable) < delta. With delta = 0.10, the Messidor-2 misses fall from 132 to 85, but coverage drops from 72% to 45%. This trade-off is a choice about clinical policy, to be revisited once v02 exists.
5. Conclusion: confidence-based referral is a useful safety layer, but on new hospitals it only helps once the model itself is better there. This supports v02 (multi-source training) and v03 (RETFound).

**Next:** re-run on v02 (T is then fitted on the pooled APTOS-val + Messidor-2-val) and compare the risk-coverage curves of v01 and v02 on the same held-out parts.

## §6 Grad-CAM lesion check, notebook prepared  *(24 Dec 2026)*
**Question (Objective 3):** does the heatmap show the lesions a doctor would look at, or something else (camera artefacts, the optic disc, image borders)?

**Data:** the 81 IDRiD segmentation images with expert pixel masks (MA, HE, EX, SE). They are aligned to the model images in notebook 01 using the same crop/pad/resize geometry (§2). The optic-disc mask is **not** counted as a lesion.

**Method:** Grad-CAM (Selvaraju et al., 2017) for the grade the model predicts.
- **EfficientNet:** the last feature map (`bn2`, 16×16 at 512 px).
- **RETFound:** the last block's tokens reshaped to 14×14.
- In both cases the map is upsampled to 512×512 and scored only inside the retina.

**Scores** (`src/xai_metrics.py`; each one has a random reference):
| Score | Meaning | Random value |
|---|---|---|
| Energy in lesions | share of total heat on lesion pixels | lesion area share |
| Energy ratio | energy in lesions ÷ lesion area share | 1× |
| Top-10% precision / recall | hottest 10% of retina vs lesions | area share / 10% |
| Pointing game | hottest pixel within 15 px of a lesion | share of retina near lesions |
| Pixel AUC | heat as a pixel-level lesion detector | 0.5 |

**Controls:**
1. A flat (uninformative) map.
2. A **shuffled** pairing, where each heatmap is scored against another image's lesions (a derangement, seed 42). This tests whether the heat follows *this* image's lesions rather than generally lesion-rich areas such as the macula.

**Checked on synthetic data:** a heatmap placed on the lesion gave an energy ratio of 29× and AUC 1.0. Random and shuffled maps gave ≤ 1× and AUC ≈ 0.5.

**Caveat for v02/v03:** they train on IDRiD *grading* images. If any of them are also among the 81 segmentation images, Grad-CAM would be measured on seen images. v01 never saw IDRiD, so its result is clean. Check the overlap before reporting v02/v03.

## §6b Grad-CAM lesion check, results on v02  *(27 Dec 2026)*
- **Run:** Kaggle kernel `gradcam-v02-effnetb3`.
  - Version 1 sat in the GPU queue for about 40 minutes and was replaced by version 2, which ran on CPU. It needs no GPU, since it only processes 81 images.
  - Outputs are in `results/gradcam/v02_effnetb3_multisource/`: `tables/table4_gradcam_vs_lesions.csv`, `per_image.csv`, `by_split.csv`, `figures/gradcam_examples.png`, `gradcam_scores.png` and `cams/cams_256.npz`.
- **Table 4** (81 IDRiD images with expert lesion masks):

| Map | Energy in lesions | Energy ratio | Top-10% precision | Top-10% recall | Pointing game | Pixel AUC |
|---|---|---|---|---|---|---|
| **Grad-CAM (v02)** | 0.061 | **2.22×** | 0.093 | **0.343** | **72.8%** | **0.719** |
| Shuffled control | 0.033 | 1.03× | 0.032 | 0.106 | 33.3% | 0.514 |
| Flat (random) map | 0.032 | 1.00× | 0.032 | 0.100 | 34.8% | 0.500 |

- **Energy ratio by lesion type:** EX 2.31×, HE 2.08×, SE 1.74×, MA 1.63×. Ratio by IDRiD segmentation split: train 2.23×, test 2.19×.
- **Interpretation:**
  - The heatmap concentrates on the expert-marked lesions about 2.2 times more than chance.
  - Its hottest point lands on or near a lesion in 73% of images, against about 35% by chance.
  - 80 of the 81 images (98.8%) have a ratio above 1× (median 1.97×).
  - The shuffled control stays at chance level. This shows the heat follows *this* image's lesions, not just regions where lesions usually appear.
  - Large, bright lesions (exudates, haemorrhages) are found best. Microaneurysms are found least well: they are tiny, and the 16×16 Grad-CAM grid is coarse.
- **Failure cases seen in the figure:**
  - IDRiD_80 has only scattered tiny lesions, and its heat sits on the macula (1.0×).
  - IDRiD_17 is grade 4, with lesions over most of the retina. When lesions cover most of the area, the maximum possible energy ratio is close to 1. So a low ratio there says little; it is a limit of the metric, not a failure of the model.
- **Open point (overlap):** v02 was trained on IDRiD *grading* train images (413). If some of the 81 segmentation images are the same photographs, Grad-CAM was measured partly on seen images.
  - This could not be checked on the laptop, because the images are only on Kaggle. It needs a pixel-hash comparison there.
  - Weak evidence against a strong effect: the segmentation train and test parts score almost the same (2.23× vs 2.19×).
  - v01 never saw IDRiD, so running the same notebook on v01 would give a clean reference if needed.

## v02 preparation: multi-source training  *(24 Dec 2026)*
**Problem:** v01 drops from 0.884 QWK on APTOS to 0.616 on Messidor-2 (domain shift). Its referable sensitivity is only 0.38 there.
**Idea:** train on images from all three sources, so the model sees several cameras, countries and grading styles.

**Fixed Messidor-2 split (`split_v2`).**
- Messidor-2 has two eyes per patient. A random split would put one eye in training and the other in testing, which inflates the scores (data leakage).
- The Kaggle copy has no patient list, so images are grouped conservatively:
  - Brest images (IMxxxxxx): consecutive numbers form one group.
  - Original Messidor images: same day + same department form one group.
- This gives 379 groups, split 50/15/35 by group with stratified group folds (seed 42). A check confirms no group crosses splits.

| Messidor-2 part | G0 | G1 | G2 | G3 | G4 | total |
|---|---|---|---|---|---|---|
| train | 514 | 164 | 210 | 36 | 6 | 930 |
| val | 151 | 34 | 52 | 26 | 12 | 275 |
| test (held out) | 352 | 72 | 85 | 13 | 17 | 539 |

The groups are coarse, so grade 4 falls unevenly across the parts (only 6 in train). This is a known limitation of grouping without patient IDs.

**Training set v02:** APTOS-train 2,563 + IDRiD-train 413 + Messidor-2-train 930 = 3,906 images.
**Model selection:** the mean of APTOS-val and Messidor-2-val QWK. A pooled QWK would be dominated by the larger APTOS set.

**Fair baseline:** v01 re-scored on exactly the new held-out parts (`results/tables/v01_on_split_v2.csv`):
| Set | n | v01 QWK | v01 ref. AUC | v01 ref. sens |
|---|---|---|---|---|
| Messidor-2 val | 275 | 0.657 | 0.785 | 0.478 |
| Messidor-2 test | 539 | 0.646 | 0.779 | 0.435 |
| IDRiD test | 103 | 0.607 | 0.884 | 0.656 |

**Code changes:**
- The metrics moved to `src/metrics.py`, which needs no torch, so they run on the laptop too. `data.py` still re-exports them.
- `kaggle/02_train_effnet.py` now builds the multi-source train and val sets and logs the val QWK per source.
- The evaluation sets are now APTOS val/test, Messidor-2 val/test and IDRiD-test.

## §3b Model 1b: v02 multi-source EfficientNet-B3, results  *(run 24 Dec, analysed 27 Dec 2026)*
- **Run:** Kaggle kernel `v02-effnetb3-multisource` v1, 179 min on 2× T4. Best epoch 9 by mean val QWK, 0.870. Files are in `experiments/v02_effnetb3_multisource/`.
- **Main result:** v01 and v02 compared on the same held-out images.

| Test set | v01 QWK | **v02 QWK** | v01 ref. AUC | **v02 ref. AUC** | v01 ref. sens | **v02 ref. sens** |
|---|---|---|---|---|---|---|
| APTOS test (550) | 0.884 | **0.898** | 0.941 | **0.978** | 0.865 | **0.928** |
| Messidor-2 test (539) | 0.646 | **0.831** | 0.779 | **0.958** | 0.435 | **0.817** |
| IDRiD test (103) | 0.607 | **0.687** | 0.884 | **0.926** | 0.656 | **0.906** |

- **Interpretation:**
  - Only the training data changed, so the gain comes from multi-source training.
  - Seeing more cameras and grading styles closes most of the Messidor-2 domain gap, and the source domain (APTOS) does not get worse.
  - IDRiD is still the weakest set. Only 413 IDRiD training images were used, and it uses different grading conventions.
- **Calibration** (Step 5 tool, re-run): T = 1.040 and tau = 0.764, fitted on APTOS-val + Messidor-2-val.
  - ECE on Messidor-2 test: 0.054 → 0.049.
  - At about 66% coverage, accuracy on the auto-graded images is 86.4% on Messidor-2 test and 93.3% on APTOS test. Only 7 and 5 referable eyes are auto-graded wrongly.
  - The tau for v01 was fitted on APTOS-val only, so the coverage numbers of the two runs should not be compared one to one.
- **Weak spots:**
  - On Messidor-2 test, G1 recall is 0.22 and G4 recall is 0.18.
  - Val loss is lowest at epoch 4, so the model still overfits.
- **Decision:** v02 becomes ★, the model for the Grad-CAM check (Step 6). v03 (RETFound) will be compared against it.
- Figures: `experiments/v02_effnetb3_multisource/figures/` (training curves, confusion matrices) and `results/calibration/v02_effnetb3_multisource/` (reliability, risk-coverage).

## FYP-1 final report draft  *(24 Dec 2026)*
- New folder `Thesis/fyp1_final/`: a copy of the mid-term report plus Chapter 4, *Implementation Progress after the Mid-Term* (about 1,700 words, 3 tables), covering the v02 work above.
- The mid-term folder is untouched. Build with `Thesis/build_fyp1_final.cmd` → `Thesis/FYP1_Final_Report_draft.pdf` (46 pages).
- The v02 results go into §4.7 once the Kaggle run is downloaded.

- **28 Dec 2026: updated for the FYP-1 Final Term Progress Defence.** The handbook asks for Chapter 3 to cover the model architecture and training, the model's fine-tuning and the SRS, and for the code to be on GitHub.
  - **New sections in Ch3:**
    - §3.8 Model Architecture and Training, with a new TikZ diagram `Figures/tikz/model_architecture.tex`.
    - §3.9 Model Fine-Tuning: strategy, a hyperparameter table, multi-source fine-tuning and temperature scaling.
    - §3.10 SRS:
      - users, an overall description, FR1–FR13 and NFR1–NFR9;
      - a use-case diagram (`Figures/tikz/use_case.tex`) and the fully dressed use case UC-1.
  - **Ch4 additions:** §4.6 v02 results, §4.7 calibration and referral, §4.8 Grad-CAM, and an updated status section.
  - **Other changes:**
    - The subtitle is now "FYP-1 Final Term Progress Report".
    - A broken `
ef` in §3.11.4 was fixed.
  - **Result:** 59 pages, builds cleanly, and no new references were added.

- **28 Dec 2026: code published on GitHub** (public): https://github.com/Mehrank-ai/dr-screening
  - 127 files, 13 MB: code, notebooks, experiment logs, predictions, results and docs.
  - Left out on purpose:
    - model weights (`*.pth`);
    - dataset images (APTOS and Messidor-2 licences forbid redistribution, so `results/figures/sample_grid.png` is excluded);
    - secrets.
  - Future changes: commit in `D:\FYP\dr-screening` and run `git push`.

## Limitations collected so far
- Not a medical device; not validated on a local (Pakistani) population.
- Messidor-2 images taken from a Kaggle mirror; licence requested from the official source.
- Explainability evaluation limited to the 81 IDRiD images that have lesion masks; possible overlap with the IDRiD grading train images not yet ruled out for v02.
- Grad-CAM resolution is coarse (16×16 for EfficientNet-B3), so microaneurysms are localised less well.
- Messidor-2 patient grouping is approximate (no patient IDs in the Kaggle copy); grade 4 is unevenly spread across split_v2.
