# Reproducibility : meta-analysis

This is code for the meta-analysis results reported in the paper.

## Files

| File | Purpose |
|---|---|
| `run_meta_analysis.py` | The analysis script (`python run_meta_analysis.py --help` lists the options). |
| `meta_analysis_data.xlsx` | All input data in one file; its README sheet describes each sheet. |
| `requirements.txt` | Python package versions. |

## What you need

**Python 3.13** (the version used to produce the results). The packages in `requirements.txt` are pinned to exact versions, which may not install on older Python versions. Check with `python --version`; if you have another version, install Python 3.13 from python.org or create a virtual environment with it, e.g.:

```
py -3.13 -m venv venv          (Windows; macOS/Linux: python3.13 -m venv venv)
venv\Scripts\activate          (macOS/Linux: source venv/bin/activate)
```

## Steps

1. Open a terminal in this folder.
2. Install the packages:
   ```
   pip install -r requirements.txt
   ```
3. Check the statistics engine (it should print `SELFTEST PASSED`):
   ```
   python run_meta_analysis.py --selftest
   ```
4. Run the analysis:
   ```
   python run_meta_analysis.py
   ```
   The results are written to a new folder, `results/`. Open `results/results_summary.md` or `results/pooled_results.csv`.
5. Optional: run the sensitivity analysis that uses only the reviewer-consensus rows:
   ```
   python run_meta_analysis.py --consensus-only
   ```
   The results are written to `results_consensus_only/`.
