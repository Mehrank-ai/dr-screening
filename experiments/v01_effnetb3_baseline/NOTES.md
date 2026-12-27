# v01 · EfficientNet-B3 baseline

**Date:** 9 Nov 2026 · **Kaggle:** `02-train-effnet` version 1, scriptVersionId 367337289 (the output was named `effnet_b3_run1` there) · **Data:** data_v2

## Setup
- `tf_efficientnet_b3.ns_jft_in1k`, 5-class softmax head, 512×512, 10.7 M parameters
- AdamW lr 3e-4, wd 1e-4, 1 warm-up epoch + cosine decay, 20 epochs, batch 16, AMP, 2× T4 DataParallel
- Cross-entropy, label smoothing 0.05, class weights 1/√freq = [0.496, 1.095, 0.667, 1.517, 1.225]
- Augmentation: random resized crop (0.85–1), h/v flip, rotation 180°, colour jitter
- Trained on APTOS train (2,563 images). Best epoch is chosen by validation QWK.

## Results (best epoch 15)
| Set | QWK | Acc | Macro-F1 | Ref. AUC | Ref. sens | Ref. spec |
|---|---|---|---|---|---|---|
| APTOS val | 0.890 | 83.2% | 0.706 | 0.950 | 0.848 | 0.951 |
| APTOS test | 0.884 | 81.3% | 0.673 | 0.941 | 0.865 | 0.936 |
| Messidor-2 | 0.616 | 64.0% | 0.407 | 0.761 | 0.383 | 0.979 |
| IDRiD (516) | 0.740 | 50.2% | 0.422 | 0.919 | 0.737 | 0.974 |

## What we learned → ideas for the next versions
- Val loss stopped improving after epoch ~5 while train QWK went to 0.995, so it overfits after epoch 10. Try stronger regularisation, fewer epochs, or mixup.
- **Domain shift is the main weakness.** On Messidor-2 most G1–G3 images are predicted G0, giving a referable sensitivity of only 0.38. On IDRiD the ranking is good (AUC 0.92) but the grades come out too low.
  - Multi-source training (v02).
  - Threshold / ordinal decoding tuned on validation.
  - TTA.
  - RETFound (v03).
- G1 and G3 are the weakest grades everywhere.
