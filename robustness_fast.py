import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

REQUIRED = ['all_checkpoints.csv', 'auroc_curves.csv']
missing = [f for f in REQUIRED if not os.path.exists(os.path.join(HERE, f))]
if missing:
    raise SystemExit(
        f"Missing required input file(s): {missing}. "
        f"Run 'python3 run_experiment.py' first (see README.md)."
    )

df = pd.read_csv(os.path.join(HERE, 'all_checkpoints.csv'))
dfA = df[df.rot_seed == 0].copy()
dfB = df[df.rot_seed == 1].copy()

FEATURES = ['max_ballisticity', 'mean_ballisticity', 'max_unit_disp',
            'top_singular_value', 'stable_rank', 'spectral_entropy',
            'step_norm_dispersion', 'max_unit_step_norm']
SPECTRAL = ['top_singular_value', 'stable_rank', 'spectral_entropy',
            'step_norm_dispersion', 'max_unit_step_norm', 'step_update_fro_norm']
DISPLACEMENT = ['max_ballisticity', 'mean_ballisticity', 'max_unit_disp', 'disp_dispersion']

def auroc_at_t(train_df, test_df, t, features):
    tr_t = train_df[train_df.t == t]
    te_t = test_df[test_df.t == t]
    Xtr = tr_t[features].values; ytr = tr_t['backdoor'].astype(int).values
    Xte = te_t[features].values; yte = te_t['backdoor'].astype(int).values
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return np.nan
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    clf = LogisticRegression(max_iter=1000, C=1.0)
    clf.fit((Xtr - mu) / sd, ytr)
    p = clf.predict_proba((Xte - mu) / sd)[:, 1]
    return roc_auc_score(yte, p)

def first_sustained_crossing(vals, ts, thresh=0.85, sustain=3):
    for i in range(len(vals) - sustain + 1):
        window = vals[i:i+sustain]
        if np.all(~np.isnan(window)) and np.all(np.array(window) >= thresh):
            return ts[i]
    return None

ts = sorted(df.t.unique())

print("=" * 70)
print("1. SUSTAIN-WINDOW SENSITIVITY (using existing full-feature AUROC curves)")
print("=" * 70)
auroc_curves = pd.read_csv(os.path.join(HERE, 'auroc_curves.csv'))
results_sustain = []
for sustain in [1, 2, 3, 5]:
    w_step = first_sustained_crossing(auroc_curves.weight_auroc_crossdataset.values, ts, sustain=sustain)
    b_step = first_sustained_crossing(auroc_curves.behavior_auroc_asr.values, ts, sustain=sustain)
    lead = (b_step - w_step) if (w_step is not None and b_step is not None) else None
    print(f"sustain={sustain}: weight_detect_step={w_step}, behavior_detect_step={b_step}, lead_time={lead}")
    results_sustain.append(dict(sustain=sustain, weight_detect_step=w_step, behavior_detect_step=b_step, lead_time=lead))

print()
print("=" * 70)
print("2. FEATURE ABLATION (cross-dataset split): full vs spectral-only vs displacement-only")
print("=" * 70)
results_feat = []
for name, feats in [('FULL_8', FEATURES), ('SPECTRAL_ONLY_6', SPECTRAL), ('DISPLACEMENT_ONLY_4', DISPLACEMENT)]:
    aucs = [auroc_at_t(dfA, dfB, t, feats) for t in ts]
    w_step = first_sustained_crossing(aucs, ts, sustain=3)
    auc5 = aucs[ts.index(5)]
    auc30 = aucs[ts.index(30)]
    print(f"{name}: detect_step={w_step}, AUROC@5={auc5:.4f}, AUROC@30={auc30:.4f}, final AUROC={aucs[-1]:.4f}")
    results_feat.append(dict(feature_set=name, detect_step=w_step, auroc_at_5=auc5, auroc_at_30=auc30, final_auroc=aucs[-1]))

print()
print("=" * 70)
print("4. STATISTICAL TEST: step-0 ASR, compromised vs clean")
print("=" * 70)
t0 = df[df.t == 0]
asr_bd = t0[t0.backdoor == True]['asr'].values
asr_cl = t0[t0.backdoor == False]['asr'].values
tstat, pval = stats.ttest_ind(asr_bd, asr_cl, equal_var=False)
u, pval_mw = stats.mannwhitneyu(asr_bd, asr_cl, alternative='two-sided')
print(f"n_compromised={len(asr_bd)}, n_clean={len(asr_cl)}")
print(f"mean ASR compromised={asr_bd.mean():.4f}, mean ASR clean={asr_cl.mean():.4f}")
print(f"Welch's t-test: t={tstat:.3f}, p={pval:.4f}")
print(f"Mann-Whitney U: U={u:.1f}, p={pval_mw:.4f}")

json.dump(dict(sustain=results_sustain, features=results_feat,
                ttest=dict(t=tstat, p=pval, mean_bd=asr_bd.mean(), mean_cl=asr_cl.mean()),
                mannwhitney=dict(U=u, p=pval_mw)),
          open(os.path.join(HERE, 'robustness_fast_results.json'), 'w'), indent=2, default=float)
