# Pipeline Integrity Audit
Detecting silent data poisoning / drift in analytics pipelines (UNSW-NB15).

## Threat model (edit this first)
Attacker: has write access to a fraction `budget` of rows in an incoming batch (source/ETL). Goal: degrade
or backdoor the downstream IDS model without tripping monitoring. Detector sees batch vs a trusted reference.
Attacks: label_flip, drift_shift, backdoor, schema_tamper. TODO: adaptive attacker aware of the detector.

## Data
**Provenance caveat:** the official release is an interactive SharePoint folder (linked from
research.unsw.edu.au/projects/unsw-nb15-dataset). The files in `data/raw/` are an UNOFFICIAL Hugging Face
mirror (`wwydmanski/UNSW-NB15`, license not stated): 36 columns (official CSVs have 45), file names swapped
vs official (we assign train/test by row count), ~40% exact duplicates. Before publishing, re-download the
official CSVs and re-run; report which version you used.

(Original instructions:)
Download UNSW-NB15 `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` from the official UNSW
page (check license) into `data/raw/`.

## Run
    python -m src.eval.run --synthetic --config configs/default.yaml   # smoke test, NOT results
    python -m src.eval.run                                             # real run
Output: `results/baseline_results.csv` (alarm rate per detector at fixed FPR, downstream F1 drop).

## Roadmap
1. Baselines (done) 2. Your detector (lineage-aware / multivariate) 3. Adaptive attacker
4. Second dataset (CIC-IDS2017) 5. Time-to-detect on a batch stream 6. Write-up + failure analysis
