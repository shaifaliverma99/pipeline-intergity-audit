# Pipeline Integrity Audit
Detecting silent data poisoning / drift in analytics pipelines (UNSW-NB15).

## Threat model (edit this first)
Attacker: has write access to a fraction `budget` of rows in an incoming batch (source/ETL). Goal: degrade
or backdoor the downstream IDS model without tripping monitoring. Detector sees batch vs a trusted reference.
Attacks: label_flip, targeted_flip, drift_shift, schema_tamper (dense columns only), backdoor_dirty (trigger on attack
rows + relabel benign), backdoor_clean (trigger on benign rows, labels untouched). Trigger = 95th percentile of the
attacker's top-8 important dense features. NOT implemented: adaptive attacker aware of the detector.

## Data
**Provenance caveat:** the official release is an interactive SharePoint folder (linked from
research.unsw.edu.au/projects/unsw-nb15-dataset). The files in `data/raw/` are an UNOFFICIAL Hugging Face
mirror (`wwydmanski/UNSW-NB15`, license not stated): 36 columns (official CSVs have 45), file names swapped
vs official (we assign train/test by row count), ~40% exact duplicates. Before publishing, re-download the
official CSVs and re-run; report which version you used.

(Original instructions:)
Download UNSW-NB15 `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` from the official UNSW
page (check license) into `data/raw/`.

## Demo app
    pip install -r requirements.txt
    streamlit run app/streamlit_app.py
Pick an attack and budget, poison one batch, see each detector's score vs threshold, backdoor success and recall drop.
One click is one anecdote; the evaluation below is the evidence.

## Evaluation
    python -m src.eval.run --synthetic                       # smoke test only, NOT results
    python -m src.eval.run --out results/main.csv            # 10 seeds (~90 min on CPU)
    python -m src.eval.run --mode sweep --out results/sweep.csv   # reference-size sweep
    python -m src.eval.summarize results/main.csv results/summary.md
    pytest -q tests
Design: reference / calibration / clean-eval / attacker pools are disjoint and shuffled (the source file is ordered);
thresholds from 100 clean batches at 5% target FPR; empirical FPR measured on 100 separate clean batches;
alarm rates with Wilson 95% CIs; backdoor ASR unconditional and conditional (attacks the clean model gets right).

## Roadmap
1. Baselines (done) 2. Your detector (lineage-aware / multivariate) 3. Adaptive attacker
4. Second dataset (CIC-IDS2017) 5. Time-to-detect on a batch stream 6. Write-up + failure analysis

## License
Code: MIT (see `LICENSE`). The UNSW-NB15 dataset is **not** covered by this license and is not included; follow its own terms.
