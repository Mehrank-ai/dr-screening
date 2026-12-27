# Experiment registry

Every training run gets **one new folder** `vNN_<model>_<what changed>/`, and **one row** in this table.
Folders are never edited or overwritten after the run. If something goes wrong, make a new version.

**Rules**
1. The version number only goes up: v01, v02, v03, …
2. Change **one main thing per version** where possible, so we know what caused the gain or the loss.
3. Model selection uses **validation QWK only**. Test sets are for reporting, never for choosing.
4. Messidor-2 and IDRiD-test stay unseen unless the row clearly says otherwise. If a run trains on part of them, it must name the held-out part it is tested on.
5. ★ marks the current best model, the one the web app uses.

**Data versions:** `split_v2` = fixed patient-grouped Messidor-2 split 930/275/539 (`src/splits/messidor2_split_v2.csv`, `tools/make_split_v2.py`). `data_v2` = notebook `01-prepare-data` version 2 (Kaggle scriptVersionId 367330149). It has the IDRiD filename fix; see THESIS_LOG §1.

| Version | Date | Model | Data / training set | What changed vs previous | Val QWK | APTOS test QWK / acc / AUC | Messidor-2 QWK | IDRiD QWK | Kaggle run | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| **v01** | 2026-11-09 | EfficientNet-B3 (NS), 512 px | data_v2 · APTOS train only | baseline | 0.890 (ep 15) | 0.884 / 81.3% / 0.941 | 0.616 | 0.740 | `02-train-effnet` v1 (scriptVersionId 367337289), 2 h 7 min | Strong in-domain, weak on Messidor-2 (G1–G3 under-called). [notes](v01_effnetb3_baseline/NOTES.md) |
| **v02** ★ | 2026-12-24 | EfficientNet-B3 (NS), 512 px | data_v2 + split_v2 · APTOS-train + IDRiD-train + Messidor-2-train (3,906) | **training data only**: multi-source; best epoch by mean(APTOS-val, Messidor-2-val) QWK | 0.870 (ep 9; APTOS 0.880 / M2 0.859) | 0.898 / 81.8% / 0.978 | **0.831** on M2-test (v01: 0.646) | **0.687** on IDRiD-test (v01: 0.607) | `v02-effnetb3-multisource` v1 (CLI push), 2 h 59 min | Domain gap mostly closed: M2-test ref. sens 0.435 → 0.817, AUC 0.779 → 0.958. G1 and G4 still weak. [notes](v02_effnetb3_multisource/NOTES.md) |
| v03 | — | RETFound ViT-L/16 (MAE, `RETFound_mae_meh`), 224 px | same as v02 (split_v2, 3,906 train) | **model only** vs v02: foundation model; layer-wise lr decay 0.65, lr 3.1e-4, wd 0.05, drop path 0.2, 30 epochs | | | | | *ready, not run yet* (`kaggle/03_train_retfound`) | Weights not zipped (0.6 GB fp16); download only if ★ |

## Folder layout of one experiment
```
vNN_name/
  NOTES.md        what was tried, why, and what we learned
  model/          *_best.pth     (weights + config + val QWK)  ← used by the app
  logs/           history.csv (per epoch), train_log.txt, run_info.json (config, versions, GPU)
  predictions/    logits_<set>.npz, predictions_<set>.csv
  tables/         metrics.csv, classification_report_<set>.txt
  figures/        training_curves, confusion matrices
```
Thesis figures for a run: `python tools/make_thesis_figures.py vNN_name` → `results/figures/vNN_*.png`.
