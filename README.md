# Robust Medical Image Segmentation Under Image Corruptions and Domain Shifts

## Motivation

A segmentation model can perform well on clean medical images but struggle when image quality changes. I wanted to investigate how much this affects skin lesion segmentation and whether introducing simple image corruptions during training can make a model more reliable. Rather than changing the network architecture, this experiment compares two versions of the same U-Net and focuses on the training data.

## Datasets and preparation

ISIC 2018 Task 1 provides the images and binary lesion masks used for training, validation and internal testing. PH² is reserved for external evaluation without fine-tuning.

| Dataset subset | Images |
|---|---:|
| ISIC original | 2,594 |
| ISIC training | 1,804 |
| ISIC validation | 392 |
| ISIC test | 393 |
| PH² external test | 200 |

All original image-mask pairs passed the readability and dimension checks. Five images were removed from ISIC because they shared perceptual hashes with other images. A further 44 potential near-duplicate pairs were identified using a perceptual hash distance of at most 5. Connected groups of similar images were kept in the same split using GroupShuffleSplit. No cross-dataset matches were detected at this threshold. The split CSV files are included so the same samples can be reused.

Images were converted to RGB, resized to 256 × 256 and normalized using ImageNet statistics. Masks were resized with nearest-neighbor interpolation and binarized at a threshold of 127. Resizing was performed once and cached in Colab to avoid decoding large original images during every epoch.

Dataset sources: [ISIC Challenge](https://challenge.isic-archive.com/data/) and [PH² database](https://www.fc.up.pt/addi/ph2%20database.html). The notebook used a third-party PH² mirror; its provenance and redistribution permissions were not independently established. Obtain the datasets under their applicable terms.

## Method

Both models use U-Net with an ImageNet-pretrained ResNet34 encoder. The encoder extracts features at different scales, while the decoder restores spatial resolution using skip connections. The output is a single-channel logit map. A sigmoid and a threshold of 0.5 convert this map into a binary prediction.

The standard model uses horizontal and vertical flips and small rotations. The robust model uses the same types of geometric augmentation, followed by a 50% probability of applying one randomly selected corruption at mild or moderate severity. Masks are not corrupted. Severe corruption is deliberately excluded from training.

| Corruption | Mild | Moderate | Severe |
|---|---:|---:|---:|
| Gaussian noise (standard deviation, 8-bit intensity) | 10 | 25 | 50 |
| Gaussian blur (kernel size) | 3 | 7 | 11 |
| Horizontal motion blur (kernel size) | 5 | 11 | 19 |
| Contrast factor | 0.8 | 0.5 | 0.2 |

These settings are manually chosen simulation parameters. Corruptions are generated on demand before normalization. Test corruptions use a fixed seed per image, so both models receive the same inputs.

## Training configuration

| Setting | Value |
|---|---|
| Architecture | U-Net / ResNet34 |
| Initial weights | Shared initialization, ImageNet encoder |
| Image size | 256 × 256 |
| Batch size | 16 |
| Maximum epochs | 15 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Loss | BCE with logits + Dice loss |
| Early stopping patience | 5 |
| Random seed | 42 |
| Hardware | Colab Tesla T4 |

Binary cross-entropy measures pixel-level errors, while Dice loss encourages overlap between the predicted and reference masks. Mixed precision is used during training. The best checkpoint is selected using clean validation Dice, not test performance. The standard model achieved its best validation Dice of 89.15% at epoch 12; the robust model reached 89.47% at epoch 9.

![Standard training curves](figures/standard_learning_curves.png)

![Robust training curves](figures/robust_learning_curves.png)

## Results

Dice measures overlap between the prediction and ground truth. IoU, precision and recall are also calculated per image and averaged across the test set. The corruption-specific Dice scores below are averages over all three severity levels. Changes are in percentage points.

| Condition | Standard Dice | Robust Dice | Change (pp) |
|---|---:|---:|---:|
| Clean ISIC 2018 | 89.89% | 89.82% | -0.07 |
| Gaussian Noise | 82.40% | 88.37% | +5.96 |
| Gaussian Blur | 88.93% | 89.56% | +0.63 |
| Motion Blur | 88.00% | 88.79% | +0.80 |
| Contrast | 85.01% | 87.95% | +2.94 |
| Mean Corrupted Dice | 86.08% | 88.67% | +2.58 |
| Severe Corruption | 81.60% | 87.00% | +5.39 |
| External PH2 | 91.39% | 90.93% | -0.46 |

![Performance comparison](figures/final_comparison.png)

The largest average improvement among individual corruption types was observed for Gaussian noise (+5.96 percentage points), followed by contrast reduction (+2.94 points). Across all 12 corruption conditions, mean Dice increased by 2.58 points. Under severe corruptions, which were not included during training, Dice improved by 5.39 points. Clean Dice decreased by only 0.07 points.

The external PH² results were slightly different: standard U-Net achieved 91.39% Dice and robust U-Net achieved 90.93%. In this experiment, corruption-aware training helped with synthetic image degradation but did not improve external dataset performance. Robustness to noise and blur does not necessarily translate into robustness to other dataset differences.

## Running the experiment

1. Open `robust_skin_lesion_segmentation.ipynb` in Google Colab and select a GPU runtime.
2. Run the installation and dataset acquisition cells. The notebook downloads data directly into `/content/robust_skin_segmentation/`; no Google Drive mount is needed. The PH² mirror may be unavailable or rate-limited.
3. Run the quality checks, splitting and preprocessing sections. Check the generated split files against the supplied CSVs before training.
4. Run standard training and corruption-aware training, followed by the evaluation sections. The final configuration is set immediately before standard training (15 epochs, batch size 16).
5. Download the checkpoint backups and final results when prompted, since Colab storage is temporary.

`requirements.txt` records the main package versions from the experiment and additional direct dependencies. The CUDA-specific PyTorch versions require a compatible environment; Colab's existing PyTorch installation is preferred. The notebook contains its own installation cells. Exact numerical reproducibility across GPU and library versions is not guaranteed.

## Repository contents

```text
robust-skin-lesion-segmentation/
├── README.md
├── .gitignore
├── requirements.txt
├── robust_skin_lesion_segmentation.ipynb
├── results/    # Metrics, training histories and duplicate checks
├── figures/    # Learning curves and performance plots
└── splits/     # Dataset split CSV files
```

The notebook contains the complete implementation, including data loading, model training, corruption generation and evaluation. Raw datasets, checkpoints and image-containing sample figures are excluded from this public package. The latter can be regenerated locally after obtaining the datasets.

## Limitations

- Perceptual hash grouping reduces duplicate leakage but does not establish patient-level independence.
- The PH² mirror was checked for counts and image-mask integrity, not authenticated against official checksums.
- The experiment uses one seed and one split; no confidence intervals or statistical significance tests were performed.
- Synthetic corruptions and their manually selected severities do not represent every real acquisition artifact.
- Cached JPEG images introduce recompression. Both models use the same cached data.
- This is an experimental portfolio project, not a clinically validated segmentation system.

## Conclusion

The results suggest that a simple corruption-aware training strategy can improve U-Net robustness to the tested image degradations without a substantial loss of clean segmentation accuracy. External generalization remains a separate challenge that would require further investigation.
