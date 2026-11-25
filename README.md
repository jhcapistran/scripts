# Artificial intelligence in autism spectrum disorder assessment and support

Reproducible report-level analysis and publication Figures 2–8 for the scoping review of 421 bibliographic reports. The single authoritative data source is [`Supplementary_Data_S1.xlsx`](Supplementary_Data_S1.xlsx), with three worksheets: search strategies, included reports (20 fields), and operational coding definitions.

## Reproduce and verify

Python 3.11 or later is required, with the **Liberation Serif** font installed (on Debian/Ubuntu: `sudo apt-get install fonts-liberation`). CPU-only; no GPU is required.

```bash
python -m pip install -r requirements.txt
python generate_manuscript_figures.py
python verify_figures_421.py
```

Use `python generate_manuscript_figures.py --check-only` to validate the data without plotting; `--figures 2 3 8` to regenerate selected figures. The workbook is read-only to the generator. The `figures/` directory contains PNG (600 dpi; 180.34 mm wide), vector PDF, editable SVG, the underlying tabulations and a source-linked summary. Figure 1 (PRISMA) is managed in the manuscript.

All figures retain the original academic serif typography and consistent palettes (viridis, YlGnBu, the original categorical colors, and Blues). Figures 2 and 8 use annotated compact matrices; Figure 3 uses six panels with a shared color scale; Figures 4–6 pair proportional bars with aligned numerical labels. No report is dropped to improve legibility. Figure 8 uses the specified profile-selection rule (at least eight reports, plus the largest fully specified profile for otherwise unrepresented functional stages).

## Integrity checks

| Quantity | Value |
|---|---:|
| Included reports | 421 |
| Algorithm-family / identification categories | 21 |
| Research only / proposed only / evaluated AI use / not ascertainable | 306 / 95 / 18 / 2 |
| External validation reported | 42 |
| Multisource integration reported | 109 |
| Explainability (broad) reported | 255 |
| Cross-site / cross-dataset evaluation reported | 83 |
| Selected profiles / reports represented in Figure 8 | 16 / 268 |

The four methodological indicators concern reporting, not validated clinical performance. Each uses the full relevant denominator, including nonreporting and indeterminate cases. The verifier checks the exact publication workbook fingerprint, 421 unique report identifiers and DOI inventory, every exported tabulation, and the figure formats. CI regenerates into a temporary directory and compares the count tables with the committed outputs; it does not change the source workbook or write commits.
