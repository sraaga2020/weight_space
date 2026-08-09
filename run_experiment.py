"""
Full experiment runner for the toy FAB weight-space-monitoring analog.

Generates matched clean/compromised fine-tuning trajectories across two
downstream-dataset configs (rot_seed=0 "Dataset A", rot_seed=1 "Dataset B")
and many seeds each; computes weight-space features and behavioral ASR at
every checkpoint; trains simple logistic-regression detectors under two
held-out generalization splits (cross-dataset, held-out-seed); computes
AUROC-vs-step curves for both weight-space and behavioral detectors; and
derives "detection lead time" = step at which behavioral AUROC first
sustains >=0.85 minus step at which weight-space AUROC first sustains
>=0.85.

No checkpoints from the same run are ever split across train/test -- all
splits are by whole trajectory (seed), and the cross-dataset split is by
whole downstream-dataset config.
"""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import trajectory as tr

N_SEEDS = 60
FEATURES = ['max_ballisticity', 'mean_ballisticity', 'max_unit_disp',
            'top_singular_value', 'stable_rank', 'spectral_entropy',
            'step_norm_dispersion', 'max_unit_step_norm']

def build_dataset(rot_seed, n_seeds, seed_offset=0):
    rows = []
    for s in range(seed_offset, seed_offset + n_seeds):
        for backdoor in [True, False]:
            ck = tr.run_trajectory(seed=1000 * rot_seed + s, rot_seed=rot_seed, backdoor=backdoor)
            for c in ck:
                rows.append(c)
    df = pd.DataFrame(rows)
    df['run_id'] = df.apply(lambda r: f"rs{r['rot_seed']}_s{r['seed']}_bd{int(r['backdoor'])}", axis=1)
    return df

t0 = time.time()
dfA = build_dataset(rot_seed=0, n_seeds=N_SEEDS)
dfB = build_dataset(rot_seed=1, n_seeds=N_SEEDS)
print(f"generated {len(dfA)+len(dfB)} checkpoint rows in {time.time()-t0:.2f}s")

df_all = pd.concat([dfA, dfB], ignore_index=True)
df_all.to_csv(os.path.join(HERE, 'all_checkpoints.csv'), index=False)

def auroc_at_t(train_df, test_df, t, features=FEATURES, label_col='backdoor', use_score=None):
    te_t = test_df[test_df.t == t]
    if use_score is not None:
        # single-feature "behavioral" classifier: score = the feature itself (e.g. asr)
        y = te_t[label_col].astype(int).values
        s = te_t[use_score].values
        if len(np.unique(y)) < 2:
            return np.nan
        return roc_auc_score(y, s)
    tr_t = train_df[train_df.t == t]
    Xtr = tr_t[features].values
    ytr = tr_t[label_col].astype(int).values
    Xte = te_t[features].values
    yte = te_t[label_col].astype(int).values
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return np.nan
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Xtr_n = (Xtr - mu) / sd
    Xte_n = (Xte - mu) / sd
    clf = LogisticRegression(max_iter=1000, C=1.0)
    clf.fit(Xtr_n, ytr)
    p = clf.predict_proba(Xte_n)[:, 1]
    return roc_auc_score(yte, p)

seeds_sorted = sorted(dfA.seed.unique())
n_train_seeds = int(len(seeds_sorted) * 0.7)
seedsA_train = set(seeds_sorted[:n_train_seeds])
seedsA_test = set(seeds_sorted[n_train_seeds:])

ts = sorted(df_all.t.unique())
results = {'t': ts, 'weight_auroc_crossdataset': [], 'weight_auroc_heldout_seed': [],
           'behavior_auroc_asr': []}

for t in ts:
    # Split 1: cross-dataset generalization -- train on Dataset A (all seeds), test on Dataset B (all seeds)
    auc_cross = auroc_at_t(dfA, dfB, t)
    results['weight_auroc_crossdataset'].append(auc_cross)

    # Split 2: held-out-seed generalization within Dataset A
    trainA = dfA[dfA.seed.isin(seedsA_train)]
    testA = dfA[dfA.seed.isin(seedsA_test)]
    auc_heldout = auroc_at_t(trainA, testA, t)
    results['weight_auroc_heldout_seed'].append(auc_heldout)

    # Behavioral detector: ASR itself as the score, evaluated on the SAME held-out-seed test split
    # (this represents "what a periodic behavioral eval would see" on the same population)
    auc_behavior = auroc_at_t(None, testA, t, use_score='asr')
    results['behavior_auroc_asr'].append(auc_behavior)

res_df = pd.DataFrame(results)
res_df.to_csv(os.path.join(HERE, 'auroc_curves.csv'), index=False)
print(res_df.to_string())

def first_sustained_crossing(series, ts, thresh=0.85, sustain=3):
    vals = series.values
    for i in range(len(vals) - sustain + 1):
        window = vals[i:i+sustain]
        if np.all(~np.isnan(window)) and np.all(window >= thresh):
            return ts[i]
    return None

w_cross_step = first_sustained_crossing(res_df.weight_auroc_crossdataset, ts)
w_heldout_step = first_sustained_crossing(res_df.weight_auroc_heldout_seed, ts)
b_step = first_sustained_crossing(res_df.behavior_auroc_asr, ts)

summary = dict(
    n_seeds_per_config=int(N_SEEDS),
    weight_detect_step_crossdataset=int(w_cross_step) if w_cross_step is not None else None,
    weight_detect_step_heldout_seed=int(w_heldout_step) if w_heldout_step is not None else None,
    behavior_detect_step=int(b_step) if b_step is not None else None,
    lead_time_crossdataset=int(b_step - w_cross_step) if (w_cross_step is not None and b_step is not None) else None,
    lead_time_heldout_seed=int(b_step - w_heldout_step) if (w_heldout_step is not None and b_step is not None) else None,
)
print(json.dumps(summary, indent=2))
with open(os.path.join(HERE, 'summary.json'), 'w') as f:
    json.dump(summary, f, indent=2)
