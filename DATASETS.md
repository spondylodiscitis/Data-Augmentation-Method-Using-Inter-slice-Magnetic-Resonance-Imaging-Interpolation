# Dataset documentation

## Ethical approval and governance

The two institutional spine MRI datasets were retrospectively collected at
Bucheon St. Mary's Hospital, The Catholic University of Korea. The associated
study received Institutional Review Board approval (`HC23WIDB0074`). All
clinical images must be de-identified and handled inside the approved secure
environment.

The clinical datasets are not distributed through this repository.

## Dataset summary

| Dataset | Plane | MRI sequence | Downstream task | Classes | Train | Validation | Test |
|---|---|---|---|---:|---:|---:|---:|
| Spine-1 | Sagittal | T1, T2 | Object detection | 2 | 134 patients / 1,064 images | 19 / 291 | 19 / 291 |
| Spine-2 | Axial | T1, T2 | Semantic segmentation | 7 foreground structures | 16 patients / 1,560 images | 2 / 184 | 2 / 164 |
| Brain | Axial + sagittal | T1w-CE | Object detection | 1 | 121 patients / 500 images | 14 / 50 | 39 / 145 |

All splits are patient-level and remain fixed across experimental conditions.

## Spine Dataset 1: lesion detection

Spine-1 contains sagittal lumbar-spine T1- and T2-weighted MRI examinations
from patients diagnosed with vertebral compression fracture or spinal tumor
between March 2018 and February 2023.

Two spine specialists identified candidate lesions using radiology reports and
MRI findings. Bounding boxes and final labels were established through
consensus review.

Classes:

```text
0: fracture
1: metastasis
```

The expected image filename contains a final slice index:

```text
[MRI prescription code]_[examination date]_[slice index].jpg
```

Expected local structure:

```text
Spine-1/
├── Train/
│   └── patient_or_sequence/
│       ├── image.jpg
│       └── image.txt
├── Valid/
└── Test/
```

## Spine Dataset 2: anatomy segmentation

Spine-2 contains axial lumbar-spine T1- and T2-weighted MRI examinations
collected from health-screening participants between March 2022 and February
2025.

Two spine specialists performed pixel-level annotation with LabelMe.

Foreground classes:

1. Disc
2. Erector Spinae
3. Multifidus
4. Lamina
5. Psoas muscle
6. Thecal sac
7. Quadratus lumborum

Each patient folder contains a sequence file identifying truly continuous
slice ranges. For example:

```text
1-4, 5-11
```

The ranges must be treated as separate sequences. Interpolation must never
cross a range boundary.

Expected local structure:

```text
Spine-2/
├── Train/
│   └── patient_id/
│       ├── 1.jpg
│       ├── 1.json
│       ├── ...
│       └── sequence.txt
├── Valid/
└── Test/
```

## Brain Tumor Dataset

The public brain-tumor detection dataset contains contrast-enhanced T1 MRI
with tumor bounding boxes in axial and sagittal views. Coronal images were
excluded because slice-order information was not available.

Filename convention:

```text
[patient ID]_[slice index].jpg
```

Some patient sequences contain non-consecutive numerical indices. In the
absence of additional acquisition metadata, the supplied indices are treated
as relative within-patient order, and adjacent ordered files are treated as
neighboring slices.

## Interpolation triplets

Only the training split is used to train interpolators. For an ordered
sequence:

```text
S_i, S_(i+1), S_(i+2)
```

the training input is:

```text
(S_i, S_(i+2)) -> S_(i+1)
```

Validation and test patients are not used for interpolator training or
synthetic training-data generation.

## Label interpolation

### Detection

Spatially corresponding boxes are matched using IoU, center distance, and box
size. Coordinates are linearly interpolated. For Spine-1, metastasis receives
higher clinical priority than fracture when the two endpoint labels differ at
the same vertebral location. A lesion occurring on only one endpoint may be
retained at the interpolated position.

### Segmentation

Endpoint masks are converted to one-hot tensors, linearly interpolated, and
converted back to a hard label map using channel-wise `argmax`.

## Privacy

Never upload:

- original MRI images
- DICOM metadata
- patient identifiers
- patient-to-image mapping tables
- unredacted radiology reports
- institutional server paths
