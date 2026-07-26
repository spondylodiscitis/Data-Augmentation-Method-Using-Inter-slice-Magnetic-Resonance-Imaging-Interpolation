# Source-code consolidation map

The supplied monolithic scripts contained overlapping implementations of:

- MRI sequence discovery and triplet construction
- YOLO label reading and interpolation
- UNet, ResUNet, AE, VAE, and PGGAN architectures
- residual interpolation prediction
- PSNR and SSIM evaluation
- dyadic r-step generation
- YOLOv8 downstream sweeps
- result CSV aggregation

These responsibilities are now separated as follows:

| Original responsibility | New module |
|---|---|
| Sequence scanning and triplets | `src/msi/data/sequence.py` |
| Triplet tensor dataset | `src/msi/data/triplet_dataset.py` |
| Interpolation models | `src/msi/models/` |
| Training and early stopping | `src/msi/interpolation/trainer.py` |
| Dyadic generation | `src/msi/interpolation/generate.py` |
| Detection label interpolation | `src/msi/labels/detection.py` |
| Segmentation mask interpolation | `src/msi/labels/segmentation.py` |
| Reconstruction metrics | `src/msi/metrics/image_quality.py` |
| YOLO downstream experiment | `src/msi/downstream/detection.py` |
| UNet segmentation experiment | `src/msi/downstream/segmentation.py` |
| Repeated protocol definitions | `src/msi/experiments/protocol.py` |
| Result aggregation | `src/msi/experiments/results.py` |

The repository intentionally contains no hard-coded institutional server
paths or clinical data.
