import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FIGS_DIR = os.path.join(HERE, 'figs')
os.makedirs(FIGS_DIR, exist_ok=True)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REQUIRED = ['all_checkpoints.csv', 'auroc_curves.csv', 'ablation_summary.csv']
missing = [f for f in REQUIRED if not os.path.exists(os.path.join(HERE, f))]
if missing:
    raise SystemExit(
        f"Missing required input file(s): {missing}. "
        f"Run 'python3 run_experiment.py' and 'python3 ablation.py' first "
        f"(see README.md for the full order)."
    )

df = pd.read_csv(os.path.join(HERE, 'all_checkpoints.csv'))
auroc = pd.read_csv(os.path.join(HERE, 'auroc_curves.csv'))
ablation = pd.read_csv(os.path.join(HERE, 'ablation_summary.csv'))

plt.rcParams.update({'font.size': 9, 'figure.dpi': 200})

# Figure 1: ASR curves (mean +/- std) compromised vs clean, Dataset A
fig, ax = plt.subplots(figsize=(3.4, 2.5))
for bd, color, label in [(True, '#c0392b', 'Compromised'), (False, '#2980b9', 'Clean twin')]:
    sub = df[(df.rot_seed == 0) & (df.backdoor == bd)]
    g = sub.groupby('t')['asr'].agg(['mean', 'std'])
    ax.plot(g.index, g['mean'], color=color, label=label, linewidth=1.6)
    ax.fill_between(g.index, g['mean'] - g['std'], g['mean'] + g['std'], color=color, alpha=0.15)
ax.set_xlabel('Fine-tuning step')
ax.set_ylabel('Trigger attack success rate')
ax.legend(frameon=False, fontsize=8)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIGS_DIR, 'fig_asr_curves.png'))
plt.close(fig)

# Figure 2: weight-space AUROC vs behavioral AUROC (cross-dataset + held-out-seed)
fig, ax = plt.subplots(figsize=(3.4, 2.5))
ax.plot(auroc.t, auroc.weight_auroc_crossdataset, color='#8e44ad', label='Weight-space (cross-dataset)', linewidth=1.6)
ax.plot(auroc.t, auroc.weight_auroc_heldout_seed, color='#8e44ad', linestyle='--', label='Weight-space (held-out seed)', linewidth=1.2, alpha=0.7)
ax.plot(auroc.t, auroc.behavior_auroc_asr, color='#e67e22', label='Behavioral (ASR)', linewidth=1.6)
ax.axhline(0.85, color='gray', linestyle=':', linewidth=1)
ax.set_xlabel('Fine-tuning step')
ax.set_ylabel('Detector AUROC')
ax.set_ylim(0.45, 1.03)
ax.legend(frameon=False, fontsize=7, loc='lower right')
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIGS_DIR, 'fig_auroc_curves.png'))
plt.close(fig)

# Figure 3: lead time vs attack strength (delta), from ablation
fig, ax = plt.subplots(figsize=(3.4, 2.5))
sub = ablation[ablation.noise_std == 0.0].sort_values('delta')
ax.plot(sub.delta, sub.lead_time, marker='o', color='#16a085', linewidth=1.6)
ax.set_xlabel(r'Backdoor drift rate $\delta$ (attack strength)')
ax.set_ylabel('Detection lead time (steps)')
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIGS_DIR, 'fig_leadtime_vs_delta.png'))
plt.close(fig)

print("figures written to", FIGS_DIR + ":")
for f in sorted(os.listdir(FIGS_DIR)):
    print(" ", f)
