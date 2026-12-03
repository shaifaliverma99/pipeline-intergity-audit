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

### Deployment (Streamlit Community Cloud)
| Item | Value |
|---|---|
| Repository | `shaifaliverma99/pipeline-intergity-audit` (branch `main`) |
| Main file | `app/streamlit_app.py` |
| Python | 3.12 (the version the app was tested on) |
| Dependencies | `requirements.txt` (unpinned; pin versions if a rebuild breaks) |
| Secrets | none needed |
| Live URL | add yours here after deploying: `https://<app-name>.streamlit.app` |

Steps: sign in at share.streamlit.io with GitHub, **Create app**, choose the repo, branch and main file above, set
Python to 3.12 under *Advanced settings*, then **Deploy**. Pushes to `main` redeploy automatically; use **Reboot app**
if it does not.

How the deployed app behaves:
- **Data.** If `data/raw/` is empty the app downloads the unofficial Hugging Face mirror (`wwydmanski/UNSW-NB15`,
  licence not stated) to a temp directory on first start. Nothing is redistributed from this repo. If the download
  fails it offers synthetic data only, which is for testing, not results.
- **Evidence tab.** It reads `results/v4_main.csv`, which is committed. Without that file the tab shows a notice.
- **Cold starts.** The first start downloads about 14 MB and calibrates the detectors; later runs reuse the cache.
- **Memory.** The free tier has limited memory and the app was not tested under that limit. If it is killed, use a
  batch size of 1000 or 2000, fewer calibration batches, and leave the C2ST detector off.
- **Not tested.** Light/dark rendering and phone layouts were not checked in a browser. Tests use Streamlit's `AppTest`.

Run the same app locally: `streamlit run app/streamlit_app.py --server.port 8611`.

## Evaluation
    python -m src.eval.run --synthetic                       # smoke test only, NOT results
    python -m src.eval.run --out results/main.csv            # 10 seeds (~90 min on CPU)
    python -m src.eval.run --mode sweep --out results/sweep.csv   # reference-size sweep
    python -m src.eval.summarize results/main.csv results/summary.md
    pytest -q tests
Design: the reference pool is disjoint from the stream; calibration, clean-eval and attack batches are independent
random batches from ONE shared stream pool (they overlap in rows). Separate pools were tried and miscalibrated
(measured false-alarm rate 17-20% for KS/PSI/label_prior vs 5% target; ~5% with a shared stream; 3-seed diagnostic).
Data is shuffled first because the source file is ordered. Backdoor ASR is reported with a control: the ASR of a model
trained on the same batch before poisoning;
thresholds from 100 clean batches at 5% target FPR; empirical FPR measured on 100 separate clean batches;
alarm rates with Wilson 95% CIs; backdoor ASR unconditional and conditional (attacks the clean model gets right).

## Results files
`results/v4_main.csv`, `results/v4_sweep.csv` and `results/v4_summary.md` are the final runs behind the paper
(10 seeds, unofficial mirror data, so not verified on the official files). Rebuild the paper tables with
`python paper/make_tables.py results/v4_main.csv results/v4_sweep.csv paper/tables`. Other files in `results/` are gitignored.

## Roadmap
1. Baselines (done) 2. Your detector (lineage-aware / multivariate) 3. Adaptive attacker
4. Second dataset (CIC-IDS2017) 5. Time-to-detect on a batch stream 6. Write-up + failure analysis

## License
Code: MIT (see `LICENSE`). The UNSW-NB15 dataset is **not** covered by this license and is not included; follow its own terms.
