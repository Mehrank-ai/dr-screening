# FYP-1 Mid-Term Presentation: material and script

**Time:** about 10 minutes, plus questions. **Speakers:** 3. **Marked out of 15.**
Slide section titles use the **exact headings of the marking form**, so the panel can tick each item as you go:

| Form item | Marks | Slides | Speaker (suggested; change as you like) | Time |
|---|---|---|---|---|
| — | — | 1 Title | Mehran | 0:20 |
| 1 Introduction | 2 | 2–5 | Mehran | 2:30 |
| 2 Background Study | 3 | 6–9 | Ali Hamza | 2:30 |
| 3 Methodology | **8** | 10–17 | Nangyal (10–14), Mehran (15–17) | 4:00 |
| — | — | 18 Early results + next steps | Ali Hamza | 0:40 |
| — | — | 19 Work distribution | Ali Hamza | 0:20 |
| 4 Presentation | 2 | (all) | everyone | — |

Methodology has more than half the marks, so it gets the most time and slides. Every one of its seven sub-items has its own slide.

Figures live in `dr-screening/results/figures/`, and the same files are in `Thesis/midterm/Figures/`.

---

## Slide 1 · Title
- An Explainable Clinical Decision-Support System for Diabetic Retinopathy Screening with LLM-Generated Report Verification
- Mehran Zaman · Ali Hamza · Nangyal Khan. Supervisor: Mr. Amir Khan
- BS Data Science, IMSciences Peshawar. FYP-1 Mid-Term Progress Defense

> *Say:* "Assalam-o-Alaikum. We are presenting our progress on an AI system that screens diabetic patients for eye damage, and that knows when to ask a doctor."

---

## INTRODUCTION (form item 1, 2 marks)

### Slide 2 · Introduction: Overview
- Diabetic retinopathy (DR): diabetes damages the blood vessels of the retina
- No symptoms early on, then possible blindness. It is preventable if caught early
- Diagnosis = one fundus photo + an eye specialist grades it 0–4 (ICDR scale)
- Grade ≥ 2 = "referable", so the patient must see a specialist

> *Say:* "Taking the photo is easy. Reading it needs a specialist, and that is the bottleneck."

### Slide 3 · Introduction: Motivation
- Pakistan has the **highest diabetes rate in the world**: 31.4% of adults, about 34.5 million people (IDF Atlas 2025)
- About **29%** of Pakistani diabetics already have some DR (Mumtaz et al., 2018)
- Specialists are in the big cities, but cameras are in the districts. The bottleneck is screening
- Safety: a model that is wrong *and confident* is dangerous

### Slide 4 · Introduction: Vision, Scope and Glossary
- **Vision:** a trustworthy first reader. It handles clear cases and refers unclear ones to a human
- **In scope:** public fundus datasets · 5-grade ICDR · external testing · confidence/referral · Grad-CAM checked on real lesions · LLM report + verifier · web app + PDF
- **Out of scope:** not a medical device · no real patients · no other eye diseases · no treatment advice · no mobile app
- **Key terms:** QWK, referable DR, Grad-CAM, hallucination. *(Keep the glossary list from the report as a backup slide.)*

### Slide 5 · Introduction: Objectives and Tools
- Objectives (short form):
  1. Grade DR 0–4
  2. Test on external data
  3. Refer uncertain cases
  4. Measure the gain from referral
  5. Grad-CAM vs real lesions
  6. LLM report
  7. Verifier
  8. Measure the reduction in unsupported sentences
  9. Web app + PDF
- Tools: Python · PyTorch · timm · OpenCV · scikit-learn · Kaggle GPUs · MedGemma/Ollama · FastAPI/React · ReportLab
- **Figure:** `system_flowchart.png`

> *Say:* "The grading model is not our main contribution. Good models already exist. Our contribution is the safety layer around it."

---

## BACKGROUND STUDY (form item 2, 3 marks)

### Slide 6 · Background Study: Deep learning for DR
- Gulshan et al. 2016 (Google, JAMA): AUC 0.99, close to eye doctors
- Ting et al. 2017 (Singapore): tested on 10 external multi-ethnic datasets
- IDx-DR (Abràmoff 2018): the **first FDA-approved autonomous AI**, with 87% sensitivity and 91% specificity
- But all of these use huge **private** datasets, so they can't be reproduced

### Slide 7 · Background Study: Public data, models and foundation models
- Public datasets: APTOS 2019, Messidor-2, IDRiD (with lesion masks)
- EfficientNet = the standard backbone in APTOS top solutions
- RETFound (Nature 2023): trained on 1.6 M retinal images and generalises better, so it will be our second model
- Real-world problem: performance drops on new hospitals and cameras (Beede 2020, Thailand clinics)

### Slide 8 · Background Study: Trust: confidence, explainability, reports
- **Confidence:** networks are over-confident (Guo 2017). Referring uncertain cases improves safety (Leibig 2017)
- **Explainability:** Grad-CAM is popular, but when measured it is often wrong (Saporta 2022, Arun 2021)
- **LLM reports:** Med-PaLM and MedGemma can write reports, but they **hallucinate** (Ji 2023)
- Self-checking methods exist (Chain-of-Verification 2023) but haven't been applied to DR reports
- **Figure:** comparison table (Table 2.3 in the report), shown as a ✔/✖ grid

### Slide 9 · Background Study: Limitations (the gaps we fill)
| Limitation in existing work | Our response |
|---|---|
| Best systems use private data | Public data + open code |
| Only internal test scores | Two external test sets |
| Answers every image, over-confident | Calibration + referral |
| Heatmaps shown, not measured | Measured on IDRiD lesion masks |
| LLM reports can hallucinate | Sentence-level verifier |
| Parts studied separately | One integrated web system |

---

## METHODOLOGY (form item 3, **8 marks**)

### Slide 10 · Methodology: Flow Chart
- **Figure:** `methodology_flowchart.png`
- Collect → match and check → preprocess → split → train → validate each epoch → test once → save everything

> *Say:* "Test sets are touched only once at the end. No decision is made on them."

### Slide 11 · Methodology: Dataset
| Dataset | Images | Country | Role |
|---|---|---|---|
| APTOS 2019 | 3,662 | India | Train / val / test |
| Messidor-2 | 1,744 | France | External test 1 |
| IDRiD grading | 516 | India | External test 2 |
| IDRiD segmentation | 81 | India | Grad-CAM check (lesion masks) |
- Messidor-2 uses specialist-adjudicated grades (Krause 2018)
- **Data-quality catch:** IDRiD reuses file names across its train and test folders. Our count check found 413 instead of 516 images, and we fixed it before training

### Slide 12 · Methodology: Features Description
- Input: an RGB fundus image, 512×512×3 after preprocessing
- Visual features the model must learn: microaneurysms, haemorrhages, hard/soft exudates, new vessels
- Output: grade 0–4, plus a derived referable yes/no
- **Figure:** `class_distribution.png`. The data is imbalanced (about 49% grade 0, about 5% grade 3), so we use class weights and macro-F1

### Slide 13 · Methodology: Dataset Preprocessing
- Steps: find retina → crop → **pad to square** (not a circle crop) → 512 px → CLAHE → Ben Graham → edge mask
- The same code runs in training and in the web app, so there's no mismatch
- The geometry is reused on the IDRiD masks, so the masks stay aligned for Grad-CAM
- Augmentation (training only): rotation, flips, small zoom, colour jitter
- **Figure:** `sample_grid.png` (download from Kaggle notebook 01 output). Ideally show a before/after pair

### Slide 14 · Methodology: Training, Validation and Test Dataset Split
- APTOS: 70 / 15 / 15, **stratified**, seed 42, giving 2,563 / 549 / 550
- Messidor-2 and IDRiD are **never** used for training. They are external tests only
- Show the per-grade split table (Table 3.4)

### Slide 15 · Methodology: Libraries
- PyTorch, timm (EfficientNet-B3), torchvision
- OpenCV (preprocessing), NumPy, pandas
- scikit-learn (split + metrics), Matplotlib (graphs)
- Next phase: pytorch-grad-cam, Ollama + MedGemma, FastAPI, React, ReportLab

### Slide 16 · Methodology: Hardware Description
- Training: **Kaggle**, 2× NVIDIA Tesla T4 (16 GB each), free, 30 GPU-h/week
- Laptop: Ryzen 5 3500U, 14 GB RAM, no CUDA. Used for analysis, the app and the demo
- Why Kaggle and not Colab: fixed quota, runs in the background, APTOS hosted there (no download on slow internet)

### Slide 17 · Methodology: Training setup (bridge to results)
- EfficientNet-B3 (10.7 M params), pretrained with Noisy Student
- AdamW, warm-up + cosine, label smoothing 0.05, class weights 1/√freq, mixed precision, 20 epochs
- Best epoch chosen by validation QWK
- **Figure:** `training_curves.png` (loss ↓, QWK ↑)

---

### Slide 18 · Early Results and Next Steps
| Test set | QWK | Accuracy | Referable AUC |
|---|---|---|---|
| APTOS test | **0.884** | 81.3% | **0.941** |
| Messidor-2 | 0.616 | 64.0% | 0.761 |
| IDRiD | 0.740 | 50.2% | 0.919 |
- Internal results are in the published range. External results drop, which confirms why referral is needed
- **We are actively improving accuracy:** multi-source training, RETFound, TTA/ensembles, higher resolution
- Next: calibration + referral → Grad-CAM on lesion masks → MedGemma report + verifier → web app + PDF
- **Figure:** `early_results.png`

> *Say:* "We are already ahead of the mid-term requirement. We have a trained model, and we are now working to improve it."

### Slide 19 · Work Distribution
*(Fill in honestly. The panel asks each member questions on their part.)*
| Member | Main responsibilities |
|---|---|
| Mehran Zaman | e.g. project lead, data pipeline and preprocessing, Kaggle training |
| Ali Hamza | e.g. literature review, evaluation metrics, report writing |
| Nangyal Khan | e.g. dataset analysis, figures, web application design |

---

## Likely panel questions (practise these)
1. **Why QWK and not just accuracy?** The grades are ordered, so a 0↔4 mistake is worse than a 0↔1 mistake. Accuracy also hides the imbalance.
2. **Why is Messidor-2 so much lower?** Domain shift: a different country, camera and grading. That's exactly why we add referral and test RETFound.
3. **Why not train on all the datasets?** We keep external sets unseen for an honest test. Next we'll try multi-source training and still keep a held-out external set.
4. **Why classification, not regression?** We need a probability for each grade for confidence and referral.
5. **Why pad instead of a circular crop?** Messidor/IDRiD retinas are cut off at the top and bottom, so a circle would delete real retina at the sides.
6. **How do you know the heatmaps are right?** We'll measure their overlap with the IDRiD lesion masks, not just look at them.
7. **What is a hallucination, and how will you catch it?** A sentence that isn't supported by the model output. The verifier checks each sentence against the structured output.
8. **Is this a medical device?** No. It's a research prototype, with no real patients.
