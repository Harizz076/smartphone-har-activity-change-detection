# Final submission

- `report/har_glrt_report.pdf`: seven-page A4 IEEE conference report
- `slides/har_glrt_slides.pdf`: ten-slide 16:9 presentation
- `figures/make_figures.py`: source for every figure used in the report and slides
- `figures/generated/`: vector PDF and 300 dpi PNG exports

| Figure | Shows |
|---|---|
| `gyro_recall_change` | per-activity recall without and with gyroscope features |
| `confusion_matrices` | confusion matrices of the selected recognition models |
| `hapt_example_trace` | GLR score on one held-out HAPT recording |
| `hapt_operating_curves` | recall against false alarms per minute for all detectors |

Regenerate the figures from the saved experiment outputs. The HAPT example
trace reads the raw recordings, so `Datasets/UCI_HAPT/` must be present
(download from https://archive.ics.uci.edu/dataset/341):

```bash
MPLCONFIGDIR=/tmp/har_glrt_mpl \
UV_CACHE_DIR=/tmp/har_glrt_uv_cache \
uv run --isolated --no-project --python 3.13 \
  --with 'matplotlib==3.11.2' --with 'numpy==2.5.4' \
  python submission/figures/make_figures.py
```

Compile the report without modifying `IEEEtran.cls`:

```bash
cd submission/report
TEXINPUTS=../../IEEE_Conference_Template: \
  latexmk -pdf -interaction=nonstopmode -halt-on-error har_glrt_report.tex
```

Compile the slide deck:

```bash
cd submission/slides
latexmk -pdf -interaction=nonstopmode -halt-on-error har_glrt_slides.tex
```

Remove LaTeX build files afterwards with `latexmk -c` in each directory.
