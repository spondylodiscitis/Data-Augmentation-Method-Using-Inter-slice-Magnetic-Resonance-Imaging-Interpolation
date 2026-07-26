from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class ExperimentCondition:
    name: str
    interpolator: Optional[str]
    conventional_augmentation: bool
    training_fraction: float
    r_depth: int
    repeat: int
    seed: int


def build_primary_protocol(configuration) -> List[ExperimentCondition]:
    """Protocol aligned with the thesis.

    Primary comparison:
      none, conventional augmentation, and six interpolation methods.

    Additional studies:
      training fractions 20/30/50/70/100 and r-depth 1/2/3.
    """
    conditions = []
    base_seed = int(configuration.project.seed)
    repeats = int(configuration.project.repeats)
    default_r = int(configuration.experiments.default_r)

    for repeat in range(repeats):
        seed = base_seed + repeat
        for method in configuration.experiments.primary_interpolators:
            if method == "none":
                interpolator = None
                conventional = False
            elif method == "conventional":
                interpolator = None
                conventional = True
            else:
                interpolator = method
                conventional = True

            conditions.append(
                ExperimentCondition(
                    name=f"primary-{method}-repeat{repeat + 1}",
                    interpolator=interpolator,
                    conventional_augmentation=conventional,
                    training_fraction=1.0,
                    r_depth=default_r,
                    repeat=repeat,
                    seed=seed,
                )
            )

        for fraction in configuration.experiments.training_fractions:
            for method in ("none", "conventional", "unet", "resunet"):
                conditions.append(
                    ExperimentCondition(
                        name=(
                            f"fraction-{fraction:.1f}-{method}-repeat{repeat + 1}"
                        ),
                        interpolator=(
                            method if method in {"unet", "resunet"} else None
                        ),
                        conventional_augmentation=method != "none",
                        training_fraction=float(fraction),
                        r_depth=default_r,
                        repeat=repeat,
                        seed=seed,
                    )
                )

        for r_depth in configuration.experiments.r_depths:
            for method in ("unet", "resunet"):
                conditions.append(
                    ExperimentCondition(
                        name=f"r{r_depth}-{method}-repeat{repeat + 1}",
                        interpolator=method,
                        conventional_augmentation=True,
                        training_fraction=1.0,
                        r_depth=int(r_depth),
                        repeat=repeat,
                        seed=seed,
                    )
                )

    return conditions
