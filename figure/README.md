# Paper figures

PNG files used in the paper. The vector PDFs and the data CSVs stay in `results/paper_figs/`.

| Figure | File | What it shows | Data |
|---|---|---|---|
| 1 | `fig_overview.png` | Overview schematic: the text clock prompt goes to the VLM (text only, no image); three possible answers (correct, full swap, one-way copy); the blocked attention path from the minute slot to the hour number. Digits are coloured by source: blue = the minute-hand number N, orange = the hour-hand number H. | None (schematic). Drawn outside `analysis/make_paper_figs.py` (redrawn 2026-12-17). |
| 2 | `fig_layer_windows.png` | Role errors (of 390 scored keys) per 4-layer window, original prompts. | `results/paper_figs/fig2_layer_windows.csv` |
| 3 | `fig_window_sweep.png` | Post hoc, exploratory: held-out role errors removed vs window size k (block vs random-words control). | `results/paper_figs/fig_window_sweep.csv` |

`analysis/make_paper_figs.py` still draws the old overview design into `results/paper_figs/fig_overview.{png,pdf}`; it is superseded by `figure/fig_overview.png`. Figures 2 and 3 here are copies of `results/paper_figs/fig_layer_windows.png` and `results/paper_figs/fig_window_sweep.png`.
