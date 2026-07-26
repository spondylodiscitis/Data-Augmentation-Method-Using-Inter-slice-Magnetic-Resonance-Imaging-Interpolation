# Experimental protocol

This document translates the undergraduate thesis protocol into executable
experiment groups.

## 1. Interpolator training

Interpolators are trained only on triplets extracted from the downstream
training patients.

Compared methods:

- Average
- Autoencoder
- Variational Autoencoder
- UNet
- ResUNet
- PGGAN

Input size is 512 × 512. The default thesis protocol uses a batch size of 32,
500 epochs, and early stopping patience of 70. The model selected by minimum
validation reconstruction loss is used to generate augmented training slices.

PSNR and SSIM are reported as reconstruction-quality descriptors. They are not
used to select the final downstream method.

## 2. Synthetic slice generation

After training, the interpolator is frozen. It generates synthetic slices only
inside the downstream training split.

At depth `r=1`, one midpoint is generated. At `r=2`, quarter and
three-quarter positions are added autoregressively. At `r=3`, the interval is
subdivided again.

## 3. Main downstream comparison

Each downstream task compares:

1. No augmentation
2. Conventional 2D augmentation
3. Conventional augmentation + Average MSI
4. Conventional augmentation + AE MSI
5. Conventional augmentation + VAE MSI
6. Conventional augmentation + UNet MSI
7. Conventional augmentation + ResUNet MSI
8. Conventional augmentation + PGGAN MSI

The only intended difference between no-MSI and +MSI conditions is insertion
of interpolated slices. Other preprocessing, augmentation, optimization, and
postprocessing settings must remain identical.

## 4. Repeated evaluation

Each condition is run 10 times. Patient splits remain fixed, while the random
seed changes between repetitions. The checkpoint with minimum validation loss
is evaluated on the held-out test split. Results are reported as mean ±
standard deviation.

## 5. Metrics

Interpolation:

- PSNR
- SSIM

Object detection:

- mAP@0.50
- mAP@0.50:0.95

Semantic segmentation:

- Dice similarity coefficient
- mean intersection over union

## 6. Additional analyses

- Training-data fractions: 20%, 30%, 50%, 70%, and 100%
- Interpolation depth: r = 1, 2, and 3
- All subsampling must be patient-level
