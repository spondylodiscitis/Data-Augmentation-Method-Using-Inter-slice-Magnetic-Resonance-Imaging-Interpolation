# MSI: Anatomy-Preserving Data Augmentation Using Inter-slice MRI Interpolation

This repository provides a modular and reproducible implementation of
**Inter-slice MRI Interpolation (MSI)** as an anatomy-preserving data
augmentation strategy.

The framework learns to reconstruct a real middle MRI slice from two
surrounding slices and then freezes the interpolator to generate additional
training slices. Its effect is evaluated on three downstream tasks:

1. Sagittal lumbar-spine lesion detection
2. Axial lumbar-spine anatomy segmentation
3. Brain-tumor object detection

The repository was reorganized from several experimental all-in-one scripts.
Shared sequence scanning, interpolation models, label interpolation, metrics,
generation, downstream training, and repeated experiment definitions are now
implemented once and reused across datasets.

## Research status

The work originated as an undergraduate thesis:

> An Anatomy-Preserving Data Augmentation Method Using Inter-slice Magnetic
> Resonance Imaging Interpolation

The project is being prepared for subsequent journal publication. Numerical
results and repository releases should therefore be versioned carefully.

## Key findings reported in the thesis

UNet and ResUNet interpolation provided the strongest reconstruction quality
and downstream performance across the evaluated tasks. Improvements were
particularly notable when the amount of training data was limited.

## Repository structure

```text
MSI/
├── config/
│   ├── default.yaml
│   └── datasets.example.yaml
├── data/
│   └── README.md
├── docs/
│   ├── AUTHORS.md
│   └── EXPERIMENT_PROTOCOL.md
├── log/
│   └── .gitkeep
├── scripts/
│   ├── profile_dataset.py
│   ├── generate_augmented_data.py
│   ├── profile_dataset.py
│   ├── run_detection.py
│   ├── run_segmentation.py
│   ├── show_protocol.py
│   └── train_interpolator.py
├── src/
│   └── msi/
│       ├── data/
│       ├── downstream/
│       ├── experiments/
│       ├── interpolation/
│       ├── labels/
│       ├── metrics/
│       ├── models/
│       └── utils/
├── tests/
├── DATASETS.md
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

## Installation

```bash
git clone <repository-url>
cd MSI

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Configuration

Copy the default configuration and replace all placeholder paths.

```bash
cp config/default.yaml config/local.yaml
```

Clinical paths must remain outside Git.

## Train an interpolator

```bash
python scripts/train_interpolator.py \
  --config config/local.yaml \
  --dataset spine1 \
  --model unet
```

Supported models:

```text
average
ae
vae
unet
resunet
pggan
```


## Generate augmented images and labels

```bash
python scripts/generate_augmented_data.py \
  --config config/local.yaml \
  --dataset spine1 \
  --model unet \
  --checkpoint outputs/interpolation/spine1/unet/best.pth \
  --r-depth 2 \
  --output outputs/augmented/spine1/unet-r2
```

The generation command creates both synthetic MRI slices and task-specific
labels. Detection boxes are spatially matched and linearly interpolated.
Segmentation masks use one-hot interpolation followed by `argmax`.

## Run downstream segmentation

```bash
python scripts/run_segmentation.py \
  --config config/local.yaml \
  --train-root /path/to/augmented/train \
  --validation-root /path/to/original/validation \
  --test-root /path/to/original/test \
  --output outputs/spine2/unet-msi
```

## Inspect the complete experiment protocol

```bash
python scripts/show_protocol.py \
  --config config/local.yaml \
  --output outputs/protocol.csv
```

The generated table includes the primary comparisons, patient-level
training-fraction experiments, `r`-depth experiments, and all 10 repetitions.

## Profile a dataset

```bash
python scripts/profile_dataset.py \
  --config config/local.yaml \
  --dataset spine2 \
  --output outputs/spine2_profile.csv
```

## Run a downstream detection experiment

```bash
python scripts/run_detection.py \
  --config config/local.yaml \
  --dataset spine1 \
  --train-images /path/to/train/images \
  --validation-images /path/to/validation/images \
  --test-images /path/to/test/images \
  --output outputs/spine1/unet-repeat1
```

## Dataset documentation

See [DATASETS.md](DATASETS.md) for cohort sizes, acquisition planes,
sequences, annotation protocols, split rules, label interpolation, and privacy
requirements.

## Experimental protocol

See [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md).

## Research team

See [docs/AUTHORS.md](docs/AUTHORS.md).

## Reproducibility principles

- Split data at the patient level.
- Train interpolation models using training patients only.
- Generate interpolated images only inside the training split.
- Keep validation and test sets unchanged.
- Keep all non-MSI settings identical between comparison conditions.
- Use fixed patient splits and different seeds for 10 repeated experiments.
- Report mean and standard deviation.
- Record exact package versions, configuration files, and commit hashes.

## Privacy and data availability

The institutional clinical datasets are not included. Do not commit clinical
images, DICOM files, patient identifiers, reports, mapping tables, or
institutional server paths.

## Citation

A journal citation will be added after publication.

Temporary citation:

```bibtex
@misc{lee2026msi,
  title        = {An Anatomy-Preserving Data Augmentation Method Using
                  Inter-slice Magnetic Resonance Imaging Interpolation},
  author       = {Lee, June and collaborators},
  year         = {2026},
  note         = {Undergraduate thesis and research software repository}
}
```

## Disclaimer

This software is intended for research use only and has not been validated for
independent clinical diagnosis or patient management.
