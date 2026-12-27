# v02 · EfficientNet-B3, multi-source training

**Date:** 24 Dec 2026 · **Kaggle:** `najeebafridy/v02-effnetb3-multisource` version 1 (pushed with the Kaggle CLI), 2× T4, 179 min · **Data:** data_v2 + split_v2

## Setup (only the training data changed vs v01)
- Same model and hyper-parameters as v01: `tf_efficientnet_b3.ns_jft_in1k`, 512 px, AdamW 3e-4, 20 epochs, label smoothing 0.05.
- Class weights 1/sqrt(freq) = [0.504, 1.047, 0.681, 1.407, 1.361].
- Train: APTOS-train 2,563 + IDRiD-train 413 + Messidor-2-train 930 = 3,906 images.
- Best epoch is chosen by the mean of APTOS-val and Messidor-2-val QWK. Best: **epoch 9**, mean 0.870 (APTOS 0.880, Messidor-2 0.859).

## Results (best epoch 9) and the change vs v01 on the same images
| Set | n | QWK | Acc | Ref. AUC | Ref. sens | Ref. spec | v01 QWK on same set |
|---|---|---|---|---|---|---|---|
| APTOS val | 549 | 0.880 | 82.0% | 0.967 | 0.915 | 0.923 | 0.890 |
| APTOS test | 550 | **0.898** | 81.8% | 0.978 | 0.928 | 0.933 | 0.884 |
| Messidor-2 val | 275 | 0.859 | 78.2% | 0.955 | 0.889 | 0.946 | 0.657 |
| Messidor-2 test (held out) | 539 | **0.831** | 79.0% | 0.958 | 0.817 | 0.969 | 0.646 |
| IDRiD test (held out) | 103 | **0.687** | 60.2% | 0.926 | 0.906 | 0.718 | 0.607 |

Per-grade recall on Messidor-2 test: G0 0.97, G1 0.22, G2 0.64, G3 0.92, G4 0.18.

## Calibration + referral (`results/calibration/v02_effnetb3_multisource/`)
- T = 1.040 and tau = 0.764, both fitted on APTOS-val + Messidor-2-val.
- v02 is already well calibrated: ECE on Messidor-2 test 0.054 → 0.049, APTOS test 0.037 → 0.036.
- With tau = 0.764, about 65% of images are graded automatically and the rest go to a doctor:

| Set | Coverage | Acc. kept | QWK kept | Referable missed while auto-graded |
|---|---|---|---|---|
| APTOS test | 65.5% | 93.3% | 0.956 | 5 |
| Messidor-2 test | 65.7% | 86.4% | 0.880 | 7 |
| IDRiD test | 40.8% | 76.2% | 0.906 | 2 |

## What we learned
- **The multi-source idea worked.** Messidor-2 test QWK rose by 0.19 and referable sensitivity nearly doubled. APTOS did not get worse (test 0.884 → 0.898).
- IDRiD improved too (0.607 → 0.687), but it is still the hardest set. Its grades are often off by one, and its specificity is low (0.72).
- It still overfits: val loss was lowest at epoch 4, while train accuracy reached 98%. Stronger augmentation or mixup could help.
- G1 (mild) and G4 (proliferative) are the weakest grades. There are few G4 images in Messidor-2 train (6), and G1 is close to G0.
- **v02 becomes ★.** It is the model for the Grad-CAM check and the web app until v03 (RETFound) is compared.

## Grad-CAM lesion check (27 Dec 2026, `results/gradcam/v02_effnetb3_multisource/`)
- On the 81 IDRiD images with expert lesion masks:
  - energy ratio **2.22×** (random 1×, shuffled 1.03×)
  - pointing game **73%** (random 35%)
  - pixel AUC **0.72**
- Best on exudates (2.31×), weakest on microaneurysms (1.63×).
- Open: check that these 81 images are not among the IDRiD grading train images.
