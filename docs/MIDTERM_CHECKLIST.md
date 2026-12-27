# FYP-1 Mid-Term Defense: what is needed and where we stand

Source: Handbook FYP (BS DS), §4.1.4 and Annexure-III. Week 11 of Semester 7. Worth **15% of FYP-1**.
Hand in: the Mid-Term report, signed by the supervisor, to the FYP Coordinator, plus a **~10-minute presentation** that includes the **work distribution** among members.
Late penalty: up to 20% of this phase's marks.

## Marking form (faculty panel, out of 15)
| # | Item | Marks | Our status |
|---|---|---|---|
| 1 | Introduction (Ch 1) | 2 | To write. Content: proposal + THESIS_LOG §0 |
| 2 | Background Study (Ch 2) | 3 | To write. This is the biggest writing job (4–5k words) |
| 3 | Methodology (Ch 3): flow chart, dataset, features description, preprocessing, train/val/test split, libraries, hardware | **8** | **Work done**. THESIS_LOG §0–§2 cover almost all of it. Flow chart still to draw |
| 4 | Presentation | 2 | Slides to make (~10 min) |

Methodology carries more than half the marks, and our work for it is already finished and logged.

## Report contents required at mid-term
**Chapter 1: Introduction (2,000–3,000 words)**
1. Overview  2. Project Motivation  3. Vision, Scope, Glossary  4. Objectives  5. Tools

**Chapter 2: Background Study / Literature Review (4,000–5,000 words)**
1. Related Work (with a comparison table of papers)  2. Limitations (gaps our project fills)

**Chapter 3: Methodology**
1. Flow chart: the whole pipeline (image → preprocessing → CNN → confidence/referral → Grad-CAM → LLM report → critic → PDF)
2. Dataset: APTOS, Messidor-2, IDRiD (THESIS_LOG §1)
3. Features description: ICDR grades 0–4, lesion types MA/HE/EX/SE, image properties
4. Preprocessing: crop, pad, resize, CLAHE, Ben Graham, mask, with sample grid figure (§2)
5. Train/val/test split: 70/15/15 stratified, seed 42; external test sets; class table (§1)
6. Libraries: PyTorch, timm, OpenCV, scikit-learn, pandas, matplotlib, pytorch-grad-cam, Ollama/MedGemma, FastAPI, ReportLab
7. Hardware: Kaggle 2× Tesla T4, laptop Ryzen 5 3500U for the app (§0)

**Not required at mid-term, but worth showing:** first training results (EfficientNet-B3, APTOS test QWK 0.884, AUC 0.94). Shown as a single "early results" slide, they demonstrate progress beyond what the form asks for.

## To-do before the defense
- [ ] Flow chart figure
- [ ] Ch 1 draft (LaTeX template)
- [ ] Ch 2 draft with 15–25 papers and a comparison table
- [ ] Ch 3 draft from THESIS_LOG
- [ ] Figures: sample grid, class distribution, flow chart (training curve optional)
- [ ] Slides (~10 min) + work-distribution slide
- [ ] Supervisor signature on the report

## Accuracy improvement (after mid-term, planned)
Ordered by expected gain on external data:
1. Train on mixed sources: add the IDRiD train part and part of Messidor-2 to training, so the model sees more than one camera.
2. RETFound foundation model (Step 4).
3. Test-time augmentation and an ensemble of EfficientNet + RETFound.
4. Higher resolution (768 px) or a larger EfficientNet.
5. Threshold tuning on the validation set, which turns regression-like ordering into better grade cut-offs.
