# Reproducibility package: Benchmark to Bedside meta-analysis

This package reproduces every meta-analysis result in the manuscript and
supplementary material (Tables 2-3, Figures 5-6, Supplementary Tables S5-S7
and Figure S1).

## Files

| File | Purpose |
|---|---|
| `run_meta_analysis.py` | Analysis script (`python run_meta_analysis.py --help` lists options) |
| `meta_analysis_data.xlsx` | All input data; its README sheet describes each sheet |
| `requirements.txt` | Pinned package versions |
| `INSTRUCTIONS.md` | Detailed run instructions |

## Requirements

Python 3.13 and the packages in `requirements.txt`.

## How to run

    python3.13 -m venv venv
    source venv/bin/activate          # Windows: venv\Scripts\activate
    pip install -r requirements.txt

    python run_meta_analysis.py --selftest         # should print SELFTEST PASSED
    python run_meta_analysis.py                    # primary analysis -> results/
    python run_meta_analysis.py --consensus-only   # sensitivity analysis -> results_consensus_only/

## Output

Results are written to `results/`. Start with `results/results_summary.md`
or `results/pooled_results.csv`.
