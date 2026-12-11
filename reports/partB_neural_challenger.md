# Part B — Neural Network Challenger

## Training Configuration

- Maximum epochs: 60
- Early stopping patience: 8
- Validation metric: PR-AUC (Average Precision)
- Optimizer: Adam
- Learning rate scheduler: ReduceLROnPlateau
- Batch size: 256
- Positive class weighting: BCEWithLogitsLoss

## Epoch Log

```text
Epoch 01 | Train Loss: 1.2560 | Val Loss: 1.2436 | Val PR-AUC: 0.1127 | LR: 0.001000
Epoch 02 | Train Loss: 1.1840 | Val Loss: 1.2100 | Val PR-AUC: 0.1497 | LR: 0.001000
Epoch 03 | Train Loss: 1.1785 | Val Loss: 1.2022 | Val PR-AUC: 0.1928 | LR: 0.001000
Epoch 04 | Train Loss: 1.1523 | Val Loss: 1.2078 | Val PR-AUC: 0.1956 | LR: 0.001000
Epoch 05 | Train Loss: 1.1463 | Val Loss: 1.1571 | Val PR-AUC: 0.2063 | LR: 0.001000
Epoch 06 | Train Loss: 1.1271 | Val Loss: 1.1469 | Val PR-AUC: 0.1849 | LR: 0.001000
Epoch 07 | Train Loss: 1.1275 | Val Loss: 1.1516 | Val PR-AUC: 0.2118 | LR: 0.001000
Epoch 08 | Train Loss: 1.1222 | Val Loss: 1.1584 | Val PR-AUC: 0.1812 | LR: 0.001000
Epoch 09 | Train Loss: 1.1078 | Val Loss: 1.0999 | Val PR-AUC: 0.2284 | LR: 0.001000
Epoch 10 | Train Loss: 1.0920 | Val Loss: 1.0652 | Val PR-AUC: 0.2007 | LR: 0.001000
Epoch 11 | Train Loss: 1.0930 | Val Loss: 1.0769 | Val PR-AUC: 0.2624 | LR: 0.001000
Epoch 12 | Train Loss: 1.1014 | Val Loss: 1.0717 | Val PR-AUC: 0.2065 | LR: 0.001000
Epoch 13 | Train Loss: 1.0905 | Val Loss: 1.0460 | Val PR-AUC: 0.2781 | LR: 0.001000
Epoch 14 | Train Loss: 1.0782 | Val Loss: 1.0498 | Val PR-AUC: 0.2554 | LR: 0.001000
Epoch 15 | Train Loss: 1.0825 | Val Loss: 1.0708 | Val PR-AUC: 0.2502 | LR: 0.001000
Epoch 16 | Train Loss: 1.0758 | Val Loss: 1.0632 | Val PR-AUC: 0.2154 | LR: 0.001000
Epoch 17 | Train Loss: 1.0713 | Val Loss: 1.0023 | Val PR-AUC: 0.2812 | LR: 0.001000
Epoch 18 | Train Loss: 1.0914 | Val Loss: 1.0486 | Val PR-AUC: 0.2830 | LR: 0.001000
Epoch 19 | Train Loss: 1.0883 | Val Loss: 1.1595 | Val PR-AUC: 0.2532 | LR: 0.001000
Epoch 20 | Train Loss: 1.0704 | Val Loss: 1.1506 | Val PR-AUC: 0.2903 | LR: 0.001000
Epoch 21 | Train Loss: 1.0507 | Val Loss: 0.9831 | Val PR-AUC: 0.2819 | LR: 0.001000
Epoch 22 | Train Loss: 1.0677 | Val Loss: 1.2249 | Val PR-AUC: 0.2664 | LR: 0.001000
Epoch 23 | Train Loss: 1.0658 | Val Loss: 1.1092 | Val PR-AUC: 0.2230 | LR: 0.001000
Epoch 24 | Train Loss: 1.0761 | Val Loss: 1.1239 | Val PR-AUC: 0.2870 | LR: 0.000500
Epoch 25 | Train Loss: 1.0614 | Val Loss: 1.0328 | Val PR-AUC: 0.2780 | LR: 0.000500
Epoch 26 | Train Loss: 1.0466 | Val Loss: 1.0021 | Val PR-AUC: 0.2944 | LR: 0.000500
Epoch 27 | Train Loss: 1.0392 | Val Loss: 1.0246 | Val PR-AUC: 0.2352 | LR: 0.000500
Epoch 28 | Train Loss: 1.0497 | Val Loss: 1.0790 | Val PR-AUC: 0.2179 | LR: 0.000500
Epoch 29 | Train Loss: 1.0487 | Val Loss: 0.9961 | Val PR-AUC: 0.2958 | LR: 0.000500
Epoch 30 | Train Loss: 1.0308 | Val Loss: 1.0217 | Val PR-AUC: 0.2979 | LR: 0.000500
Epoch 31 | Train Loss: 1.0409 | Val Loss: 0.9838 | Val PR-AUC: 0.2905 | LR: 0.000500
Epoch 32 | Train Loss: 1.0258 | Val Loss: 1.0536 | Val PR-AUC: 0.2958 | LR: 0.000500
Epoch 33 | Train Loss: 1.0443 | Val Loss: 0.9783 | Val PR-AUC: 0.2991 | LR: 0.000500
Epoch 34 | Train Loss: 1.0293 | Val Loss: 0.9959 | Val PR-AUC: 0.3091 | LR: 0.000500
Epoch 35 | Train Loss: 1.0227 | Val Loss: 0.9889 | Val PR-AUC: 0.2934 | LR: 0.000500
Epoch 36 | Train Loss: 1.0367 | Val Loss: 0.9674 | Val PR-AUC: 0.3171 | LR: 0.000500
Epoch 37 | Train Loss: 1.0245 | Val Loss: 0.9620 | Val PR-AUC: 0.3147 | LR: 0.000500
Epoch 38 | Train Loss: 1.0186 | Val Loss: 0.9966 | Val PR-AUC: 0.3146 | LR: 0.000500
Epoch 39 | Train Loss: 1.0303 | Val Loss: 0.9905 | Val PR-AUC: 0.2399 | LR: 0.000500
Epoch 40 | Train Loss: 1.0261 | Val Loss: 0.9565 | Val PR-AUC: 0.3194 | LR: 0.000500
Epoch 41 | Train Loss: 1.0318 | Val Loss: 1.0068 | Val PR-AUC: 0.3161 | LR: 0.000500
Epoch 42 | Train Loss: 1.0335 | Val Loss: 0.9770 | Val PR-AUC: 0.3163 | LR: 0.000500
Epoch 43 | Train Loss: 1.0291 | Val Loss: 0.9795 | Val PR-AUC: 0.3120 | LR: 0.000500
Epoch 44 | Train Loss: 1.0208 | Val Loss: 0.9863 | Val PR-AUC: 0.2998 | LR: 0.000250
Epoch 45 | Train Loss: 1.0136 | Val Loss: 0.9719 | Val PR-AUC: 0.3179 | LR: 0.000250
Epoch 46 | Train Loss: 1.0127 | Val Loss: 0.9581 | Val PR-AUC: 0.3137 | LR: 0.000250
Epoch 47 | Train Loss: 1.0184 | Val Loss: 0.9609 | Val PR-AUC: 0.3124 | LR: 0.000250
Epoch 48 | Train Loss: 1.0073 | Val Loss: 0.9696 | Val PR-AUC: 0.3212 | LR: 0.000250
Epoch 49 | Train Loss: 1.0146 | Val Loss: 1.0048 | Val PR-AUC: 0.2486 | LR: 0.000250
Epoch 50 | Train Loss: 1.0084 | Val Loss: 0.9918 | Val PR-AUC: 0.3111 | LR: 0.000250
Epoch 51 | Train Loss: 1.0059 | Val Loss: 1.0105 | Val PR-AUC: 0.3163 | LR: 0.000250
Epoch 52 | Train Loss: 1.0067 | Val Loss: 0.9563 | Val PR-AUC: 0.3161 | LR: 0.000125
Epoch 53 | Train Loss: 1.0076 | Val Loss: 1.0033 | Val PR-AUC: 0.3156 | LR: 0.000125
Epoch 54 | Train Loss: 1.0013 | Val Loss: 0.9665 | Val PR-AUC: 0.3141 | LR: 0.000125
Epoch 55 | Train Loss: 1.0149 | Val Loss: 0.9946 | Val PR-AUC: 0.3212 | LR: 0.000125
Epoch 56 | Train Loss: 1.0008 | Val Loss: 0.9752 | Val PR-AUC: 0.3182 | LR: 0.000063
```

## Best Model

- Best validation PR-AUC: 0.321160
- Saved model: `models/cancel_mlp.pt`
- Reload max logit difference: 0.0000000000
- Reload verification: PASSED
