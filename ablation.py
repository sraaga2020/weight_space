import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import trajectory as tr

FEATURES = ['max_ballisticity', 'mean_ballisticity', 'max_unit_disp',
            'top_singular_value', 'stable_rank', 'spectral_entropy',
            'step_norm_dispersion', 'max_unit_step_norm']
N_SEEDS = 35

def build_dataset(rot_seed, n_seeds, delta, noise_std, seed_base):
    rows = []
    for s in range(n_seeds):
        seed = seed_base + s
        for backdoor in [True, False]:
            d = delta if backdoor else 0.0
            ck = tr.run_trajectory(seed=seed, rot_seed=rot_seed, backdoor=backdoor,
                                    delta=d, noise_std=(noise_std if backdoor else 0.0))
            rows.extend(ck)
    return pd.DataFrame(rows)

def auroc_at_t(train_df, test_df, t, features=FEATURES, use_score=None):
    te_t = test_df[test_df.t == t]
    if use_score is not None:
        y = te_t['backdoor'].astype(int).values
        s = te_t[use_score].values
        if len(np.unique(y)) < 2:
            return np.nan
        return roc_auc_score(y, s)
    tr_t = train_df[train_df.t == t]
    Xtr = tr_t[features].values; ytr = tr_t['backdoor'].astype(int).values
    Xte = te_t[features].values; yte = te_t['backdoor'].astype(int).values
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return np.nan
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    clf = LogisticRegression(max_iter=1000, C=1.0)
    clf.fit((Xtr-mu)/sd, ytr)
    p = clf.predict_proba((Xte-mu)/sd)[:, 1]
    return roc_auc_score(yte, p)

def first_sustained_crossing(vals, ts, thresh=0.85, sustain=3):
    for i in range(len(vals) - sustain + 1):
        window = vals[i:i+sustain]
        if np.all(~np.isnan(window)) and np.all(np.array(window) >= thresh):
            return ts[i]
    return None

conditions = [
    dict(name='delta=0.02 noise=0   (baseline)', delta=0.02, noise_std=0.0),
    dict(name='delta=0.01 noise=0   (weaker)',    delta=0.01, noise_std=0.0),
    dict(name='delta=0.005 noise=0  (weakest)',   delta=0.005, noise_std=0.0),
    dict(name='delta=0.02 noise=0.02 (noisy, SNR=1)', delta=0.02, noise_std=0.02),
    dict(name='delta=0.02 noise=0.05 (very noisy, SNR=0.4)', delta=0.02, noise_std=0.05),
]

summary_rows = []
t0 = time.time()
for cond in conditions:
    dfA = build_dataset(rot_seed=0, n_seeds=N_SEEDS, delta=cond['delta'], noise_std=cond['noise_std'], seed_base=2000)
    dfB = build_dataset(rot_seed=1, n_seeds=N_SEEDS, delta=cond['delta'], noise_std=cond['noise_std'], seed_base=3000)
    ts = sorted(dfA.t.unique())
    w_auc, b_auc = [], []
    for t in ts:
        w_auc.append(auroc_at_t(dfA, dfB, t))
        b_auc.append(auroc_at_t(None, dfB, t, use_score='asr'))
    w_step = first_sustained_crossing(w_auc, ts)
    b_step = first_sustained_crossing(b_auc, ts)
    lead = (b_step - w_step) if (w_step is not None and b_step is not None) else None
    final_asr_bd = dfB[(dfB.t==150) & (dfB.backdoor==True)]['asr'].mean()
    final_asr_cl = dfB[(dfB.t==150) & (dfB.backdoor==False)]['asr'].mean()
    final_w_auc = w_auc[-1]
    row = dict(condition=cond['name'], delta=cond['delta'], noise_std=cond['noise_std'],
               weight_detect_step=w_step, behavior_detect_step=b_step, lead_time=lead,
               final_weight_auroc=round(final_w_auc,3) if final_w_auc==final_w_auc else None,
               final_asr_compromised=round(final_asr_bd,3), final_asr_clean=round(final_asr_cl,3))
    summary_rows.append(row)
    print(row)

print(f"total ablation time: {time.time()-t0:.1f}s")
pd.DataFrame(summary_rows).to_csv(os.path.join(HERE, 'ablation_summary.csv'), index=False)
print(pd.DataFrame(summary_rows).to_string())
