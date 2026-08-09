# Weight-Space Monitoring for Fine-Tuning-Activated Backdoors

Code accompanying "Weight-Space Monitoring for Early Detection of
Fine-Tuning-Activated Backdoors: A Controlled Mechanistic Study"
(Nagandla & Reddy, MIT).

Pure NumPy / pandas / scikit-learn / scipy / matplotlib — no GPU, no
PyTorch, no internet access required. Every number and figure in the
paper is reproduced by running the six scripts below, in order, from
this folder.

Total runtime on a normal laptop CPU: well under two minutes.

## 1. Requirements

Python 3.8+. Install dependencies with:

```bash
pip3 install numpy pandas scikit-learn scipy matplotlib
```

If your system refuses with an "externally-managed-environment" error
(common on newer Debian/Ubuntu or Homebrew Python), either add `--user`:

```bash
pip3 install --user numpy pandas scikit-learn scipy matplotlib
```

or use a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip3 install numpy pandas scikit-learn scipy matplotlib
```

## 2. Run everything, in this exact order

All five scripts must be run **from inside this folder** (`cd` into it
first) so they can find each other and write their output files here.
Each script is self-locating (it finds its own directory automatically),
so it does not matter where on disk you put this folder — just `cd`
into it before running.

```bash
cd weight_space_fab_code     

python3 run_experiment.py     
python3 ablation.py          
python3 ablation_bootstrap.py
python3 robustness_fast.py   
python3 bootstrap_fast.py     
python3 make_figures.py       

```

`run_experiment.py` must be run before `robustness_fast.py` and
`bootstrap_fast.py`; both `run_experiment.py` and `ablation.py` must be
run before `make_figures.py`. `ablation_bootstrap.py` only needs
`trajectory.py` and can be run any time after `ablation.py`. If you run
a script before its prerequisites, it will stop immediately with a
clear message telling you which script to run first — it will not fail
with a confusing Python traceback.

## 3. What each script does

- `model.py` — manual NumPy MLP (forward/backward pass, softmax
  cross-entropy, SGD with momentum). No PyTorch dependency.
- `data.py` — synthetic Gaussian-blob classification task and the fixed
  adversarial trigger construction.
- `trajectory.py` — the core mechanistic analog: pretrains a base model,
  adds a frozen extra hidden unit (trigger-aligned for the compromised
  trajectory, random-direction for the clean twin), decouples it from
  ordinary fine-tuning gradients, and computes the eight weight-space
  features (spectral + cumulative-displacement/"ballisticity") at every
  checkpoint. Imported by the scripts below, not run directly.
- `run_experiment.py` — main experiment: builds the 240-trajectory
  dataset (two downstream-dataset configs x 60 seeds x clean/compromised),
  fits the cross-dataset and held-out-seed logistic-regression detectors
  at every checkpoint, computes AUROC-vs-step curves and the
  detection-lead-time metric.
- `ablation.py` — dose-response ablation across backdoor drift rate (δ)
  and injected noise (350 additional trajectories, self-contained);
  writes the point estimates in Table I.
- `ablation_bootstrap.py` — bootstrap 95% CIs (200 resamples of the 35
  seed pairs per condition) for each of the five dose-response
  conditions; writes the CI column in Table I. This is what shows the
  lead-time advantage is well supported at low-to-moderate noise but
  not statistically distinguishable from zero at the heaviest noise
  level tested (SNR = 0.4) — see the paper's Discussion section.
- `robustness_fast.py` — sustain-window sensitivity check (1/2/3/5
  consecutive checkpoints), spectral-only vs. displacement-only feature
  ablation, and the Welch's t-test / Mann-Whitney U test on step-0 ASR.
- `bootstrap_fast.py` — 200-replicate bootstrap resampling (matched
  clean/compromised pairs preserved) giving 95% CIs on the weight-detect
  step, behavior-detect step, and detection lead time.
- `make_figures.py` — generates the three paper figures from the CSVs
  produced above.

## 4. How to know it worked

After `run_experiment.py`, the printed JSON summary should read:

```json
{
  "n_seeds_per_config": 60,
  "weight_detect_step_crossdataset": 5,
  "weight_detect_step_heldout_seed": 5,
  "behavior_detect_step": 25,
  "lead_time_crossdataset": 20,
  "lead_time_heldout_seed": 20
}
```

After `bootstrap_fast.py`, the printed JSON should show
`"weight_step_ci": [5.0, 5.0]` and `"lead_time_ci": [10.0, 20.0]`. All
random seeds are fixed in-code, so these exact numbers (matching the
paper) should appear on every machine, every run — if a number differs,
something is wrong (see Troubleshooting).

After `ablation_bootstrap.py`, the baseline condition should show
`"lead_time_ci": [15.0, 20.0]`, and the last condition (SNR = 0.4)
should show `"lead_time_ci": [-10.0, 50.0]` — the interval that crosses
zero and motivates the caveat in the paper's Discussion section.

## 5. Troubleshooting

- **`ModuleNotFoundError: No module named 'numpy'`** (or pandas/sklearn/
  scipy/matplotlib) — the dependencies aren't installed for the `python3`
  you're running. Re-run the `pip3 install` command above with the exact
  same `python3` you use to run the scripts (`python3 -m pip install ...`
  is the most reliable form if you have multiple Python installs).
- **`Missing required input file(s): [...]`** — you ran a script out of
  order. The message tells you exactly which script to run first; see
  the ordered list in section 2.
- **`FileNotFoundError` mentioning `/tmp/exp`** — you're using an old
  copy of these files. Every script in this package locates its own
  directory automatically (via `os.path.dirname(os.path.abspath(__file__))`)
  and reads/writes only inside this folder; none of the current scripts
  reference `/tmp/exp` or any other hardcoded path. Re-download this
  package if you see that path anywhere in an error.
- **Numbers differ slightly from the paper** — check you're on the
  unmodified scripts (all seeds are fixed) and that you ran the scripts
  in the order in section 2. Floating-point differences at the 4th+
  decimal place from different BLAS/LAPACK builds are expected and
  harmless; differences in the reported integer detect-steps or CI
  bounds are not and indicate a real problem — please open an issue.

## 6. Important scope note

This is a small, fully numerical mechanistic *analog* of the FAB
(finetuning-activated backdoor) threat model — a hand-constructed toy
MLP, not a reproduction of FAB's actual meta-learned attack on a real
LLM. See the paper's Discussion and Limitations sections (Sections VII
and VIII) for a full discussion of what does and does not plausibly
transfer to LLM scale.

## Citation

If you use this code, please cite the paper (see the manuscript for full
bibliographic details) and the original FAB paper:

Gloaguen, T., Vero, M., Staab, R., and Vechev, M. "Watch your steps: Dormant
Adversarial Behaviors that Activate upon LLM Finetuning." arXiv:2505.16567, 2025.
