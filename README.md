# FashionSense

**Deep learning for automated fashion catalogue intelligence** — hierarchical product
classification, visual similarity search, and a controlled test of generative augmentation for
cold-start categories.


I spend more time than I would like to admit filtering online shops. The thing that frustrates me
most is not a missing item — it is the item that is already there, sitting three categories away
from where I looked, invisible because someone glanced at a supplier photograph and made a judgement
call that went the other way. This project asks how much of that work a neural network can take
over, and - more interestingly - whether the result is honest enough to actually trust.

 **The report is [`FashionSense.ipynb`](FashionSense.ipynb)** - you can start there.

---

## The problem

Every item in an online fashion catalogue carries a category label, and that label decides which
page it appears on, which filters retrieve it and which size chart is shown. In a catalogue turning
over tens of thousands of items a season, those labels are assigned by hand from a supplier
photograph — slowly, inconsistently, and with wildly asymmetric consequences. A shirt filed as a
pullover is still in Topwear and still findable. A bag filed as an ankle boot is in the wrong
department entirely and is effectively unsellable until someone notices.

This project asks how much of that work a neural network can take over, whether the result is
trustworthy enough to deploy, and what to do about the categories that have almost no data yet.

## What is in here

| | |
|---|---|
| **Recognition** | A ladder of five models, from an MLP to a multi-task residual network predicting both article type and commercial department. Each rung adds exactly one idea. |
| **Statistical rigour** | Every improvement is tested with McNemar's paired test, bootstrap confidence intervals and Holm–Bonferroni correction, and compared against measured seed-to-seed noise. |
| **Ablation** | Eight configurations isolating what each component of the final recipe actually contributes. |
| **Business metrics** | A department-aware cost model, expected mis-tagging cost per 1 000 items, and the share of the catalogue that can be auto-tagged at 99 % precision. |
| **Calibration** | Temperature scaling, so the confidence can be used as a routing signal. |
| **Robustness** | Six corruption families × five severities, holding the model fixed and degrading the inputs. |
| **Visual search** | The classifier's own embedding indexed for k-NN retrieval, evaluated with P@k, R@k and mAP against a raw-pixel control. |
| **Explainability** | Grad-CAM over the hardest confusions in the dataset. |
| **Generative models** | A conditional VAE and a conditional GAN, scored on fidelity *and* mode coverage. |
| **Cold-start experiment** | Does generative augmentation beat classical augmentation when a new category has only 10–100 photographs? Designed so the generator gets no privileged data. |

## Headline results

| | |
|---|---|
| Best classical baseline (our re-run of Xiao et al.) | 0.8765 accuracy |
| Best deep model | **0.9455** accuracy, 0.9453 macro-F1 |
| Run-to-run noise across 3 seeds | 0.0011 accuracy |
| Department (coarse) accuracy | 0.9870 — three quarters of errors keep the item in the right department |
| Expected mis-tagging cost | 107 units per 1 000 items |
| Calibration error after temperature scaling | 0.0131 (from 0.0311) |
| Catalogue auto-taggable at 99 % precision | **84 %** |
| Visual search mAP@10 | 0.945 learned vs 0.867 raw-pixel control |

Three findings are worth pulling out, because in each case the first version of
the result did not survive scrutiny:

- **Depth alone made things worse.** `FashionResNet` without augmentation scores
  *below* the far smaller CNN (0.9346 vs 0.9404), and McNemar puts that regression
  at p = 0.011. It reaches 100.0 % training accuracy — the extra capacity went into
  memorising. Only once augmentation is added does depth pay off (0.9455).
- **The multi-task department head is an exact null.** The two models disagree on
  315 test items, splitting 143 / 143 (p = 0.95). It changes *which* items are
  wrong, not how many.
- **Generative augmentation does not solve the cold-start problem.** It appeared
  to beat every alternative — until an oversampling control that simply duplicates
  the few real images beat *it* at every data budget (0.312 vs 0.070 new-class F1
  at ten images per class). The benefit was class rebalancing, not synthesis.

Two further results that a clean test set alone would have hidden: augmentation
buys robustness to precisely the corruptions it simulates (+10 pp under rotation)
and *costs* robustness to those it does not (−18 pp under Gaussian noise); and
label smoothing leaves the model mildly **under**-confident, so temperature
scaling sharpens it rather than softening it.

## Repository layout

```
FashionSense.ipynb          the research report (read this)
src/fashionsense/           all library code; the notebook only calls functions
  config.py                 paths, label taxonomy, cost model, experiment defaults
  data.py                   download, integrity audit, stratified splitting, GPU batching
  augment.py                GPU-side crop / flip / rotation / cut-out
  models.py                 LinearProbe, MLP, SmallCNN, FashionResNet (+ multi-task heads)
  engine.py                 the single shared training and evaluation loop
  metrics.py                metric panel, including the catalogue cost metrics
  stats.py                  bootstrap intervals, McNemar's test, Holm–Bonferroni
  calibration.py            temperature scaling
  retrieval.py              embedding search and ranking metrics
  robustness.py             corruption suite
  explain.py                Grad-CAM
  generative.py             conditional VAE, conditional GAN, sample-quality metrics
  viz.py                    every figure in the report
tests/                      187 unit tests
scripts/                    reproducible experiment entry points (01–07)
artifacts/                  cached results, predictions and figures
```

## Reproducing everything

Requires Python ≥ 3.10. A CUDA GPU is optional but the experiments were run on one (RTX 4060);
everything falls back to CPU.

```bash
pip install -r requirements.txt
pip install -e .

# For a CUDA build of PyTorch, install it from the PyTorch index instead:
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130

python scripts/01_prepare_data.py      # download + data quality audit
python scripts/02_run_baselines.py     # classical ML reference points
python scripts/03_train_deep.py        # architecture ladder + seed study
python scripts/04_ablations.py         # component ablation
python scripts/05_generative.py        # conditional VAE and GAN
python scripts/06_lowdata_study.py     # cold-start experiment
python scripts/07_downstream.py        # search, calibration, robustness, t-SNE

pytest                                 # 187 unit tests
jupyter lab FashionSense.ipynb         # render the report
```

Each script writes a JSON file to `artifacts/results/` and cached predictions to `artifacts/preds/`.
The notebook reads those artefacts and renders them; **it never retrains a model**, which is what
guarantees that every figure and every table in the report describes the same fitted models.

## How I made the key calls

- **The whole dataset lives on the GPU.** Fashion-MNIST is ~220 MB as float32. I tried a standard
  `DataLoader` first and watched it pay the Windows multiprocessing startup overhead on every epoch —
  keeping the data resident and writing augmentation as batched tensor ops was the obvious fix.
- **Normalisation statistics come from the training slice only**, never from all 60 000 images. This
  one cost me a silent data leak in an earlier project; this time a unit test asserts it by verifying
  the validation split does *not* have zero mean and unit variance.
- **Model selection is on validation macro-F1, not accuracy**, because accuracy hid a near-collapsed
  class on the first run and I did not notice until I looked at the per-class breakdown.
- **Metrics are re-implemented and cross-checked against scikit-learn** rather than calling the
  library directly, so the report can show the formula and still claim it matches the standard.
- **The test split is touched once**, after model selection is finished. This is easy to say and
  surprisingly easy to accidentally violate — the unit tests catch it.

## Acknowledgments

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) was created by Han Xiao, Kashif
Rasul and Roland Vollgraf at Zalando Research — a dataset that manages to be genuinely difficult
while fitting in a single GPU tensor.

The implementation is built on PyTorch, scikit-learn, NumPy, Matplotlib, SciPy and Jupyter. None
of this was possible without the open-source community that built and maintains those libraries.

## Data

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (Xiao, Rasul & Vollgraf, 2017),
MIT licence — 70 000 28×28 grayscale images across 10 article types, downloaded automatically by
`scripts/01_prepare_data.py`. The `data/` directory is not committed.

## Extra information
[LachineMearning](https://lachinemearning.com/course.html#dl) - The deep learning part has introductikon and goes into details plus provides sources where you can learn as much as you want.
[Fashion Products Recommendation CNN Model in Python | Deep Learning Project](https://www.youtube.com/watch?v=Quz0-rdiAhI)

## Future plan
Make small HTML project based on this where the user can paste an image and the model can recognize and recommend similar products.
Options:

Flask/FastAPI backend + simple HTML frontend
ONNX export → run in browser via ONNX.js / WebAssembly (complex but no server needed)
TorchScript + some JS bridge (impractical) The simplest approach is a Flask backend with a single HTML page. I'll create an API endpoint that accepts uploaded images, preprocesses them to 28×28 grayscale, runs inference with the best model, and returns predictions with confidence scores. The HTML page will have a file upload area with drag-and-drop support that calls this API and displays the results.
I need to account for a few things: user photos will be larger color images that need conversion to grayscale, FashionMNIST training data uses inverted colors (white-on-black) so I may need to handle that, and I'll apply the same normalization from training (mean=0.286, std=0.353). The cleanest solution is a single Flask file serving both the API and the HTML interface. I'll outline the implementation approach with Flask as the backend, handling the image preprocessing pipeline to account for the color inversion issue between training data and real photos

## Licence

MIT
