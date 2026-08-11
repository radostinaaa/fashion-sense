"""FashionSense: deep learning for automated fashion catalogue intelligence.

The package is organised so that the research notebook only ever *calls*
functions; no experiment logic lives in notebook cells.

Modules
-------
config       Immutable project constants: paths, class names, taxonomy, seeds.
utils        Reproducibility, device selection, timing, JSON/NPZ persistence.
data         Dataset download, integrity checks, splitting, normalisation.
augment      GPU-side data augmentation (crop, flip, cutout, rotation).
models       Model architectures, from a linear probe to a multi-task ResNet.
engine       Generic training / evaluation loops shared by every experiment.
metrics      Classification metrics, per-class breakdowns, calibration error.
stats        Statistical testing: bootstrap CIs, McNemar's test.
calibration  Temperature scaling and reliability analysis.
retrieval    Embedding extraction and k-NN visual search evaluation.
robustness   Synthetic corruptions for stress-testing trained models.
explain      Grad-CAM saliency for convolutional models.
generative   Conditional VAE and conditional GAN for garment synthesis.
viz          Every figure used in the report.
"""

__version__ = "1.0.0"
