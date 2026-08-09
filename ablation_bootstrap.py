"""
Bootstrap confidence intervals for the dose-response ablation (Table I in
the paper).

`ablation.py` reports a single point-estimate lead time per condition from
one run of 35 matched seed pairs. This script resamples those 35 pairs
200 times (with replacement, matched clean/compromised pairs preserved,
same procedure as `bootstrap_fast.py` uses for the main result) to put a
95% CI on the lead time for each of the five dose-response conditions.

This is what turned up the finding reported in the paper's Discussion
section: the lead-time advantage is well supported at low-to-moderate
noise, but at the heaviest noise level tested (SNR = 0.4) the 95% CI
crosses zero, so it should not be read as an established result at that
noise level.

Run after `run_experiment.py` (needs trajectory.py; does not need
run_experiment.py's output file). Takes about a minute on a normal
laptop CPU.
"""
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
N_BOOT = 200

CONDITIONS = [
    dict(name='delta=0.02 noise=0    (baseline)',            delta=0.02,  noise_std=0.0),
    dict(name='delta=0.01 noise=0    (weaker)',               delta=0.01,  noise_std=0.0),
    dict(name='delta=0.005 noise=0   (weakest)',              delta=0.005, noise_std=0.0),
    dict(name='delta=0.02 noise=0.02 (noisy, SNR=1)',         delta=0.02,  noise_std=0.02),
    dict(name='delta=0.02 noise=0.05 (very noisy, SNR=0.4)',  delta=0.02,  noise_std=0.05),
]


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


def to_arrays(df, ts):
    seeds = sorted(df.seed.unique())
    Xt_bd, Xt_cl, asr_bd, asr_cl = {}, {}, {}, {}
    for t in ts:
        st = df[df.t == t]
        st_bd = st[st.backdoor == True].set_index('seed').loc[seeds]
        st_cl = st[st.backdoor == False].set_index('seed').loc[seeds]
        Xt_bd[t] = st_bd[FEATURES].values
        Xt_cl[t] = st_cl[FEATURES].values
        asr_bd[t] = st_bd['asr'].values
        asr_cl[t] = st_cl['asr'].values
    return seeds, Xt_bd, Xt_cl, asr_bd, asr_cl


def auroc_from_arrays(Xtr, ytr, Xte, yte):
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return np.nan
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    clf = LogisticRegression(max_iter=500, C=1.0)
    clf.fit((Xtr - mu) / sd, ytr)
    p = clf.predict_proba((Xte - mu) / sd)[:, 1]
    return roc_auc_score(yte, p)


def first_sustained(vals, ts, sustain=3, thresh=0.85):
    for i in range(len(vals) - sustain + 1):
        w = vals[i:i + sustain]
        if np.all(~np.isnan(w)) and np.all(np.array(w) >= thresh):
            return ts[i]
    return None


def run_condition(idx, cond):
    t0 = time.time()
    dfA = build_dataset(rot_seed=0, n_seeds=N_SEEDS, delta=cond['delta'],
                         noise_std=cond['noise_std'], seed_base=2000)
    dfB = build_dataset(rot_seed=1, n_seeds=N_SEEDS, delta=cond['delta'],
                         noise_std=cond['noise_std'], seed_base=3000)
    ts = sorted(dfA.t.unique())
    seedsA, XtA_bd, XtA_cl, asrA_bd, asrA_cl = to_arrays(dfA, ts)
    seedsB, XtB_bd, XtB_cl, asrB_bd, asrB_cl = to_arrays(dfB, ts)
    nA, nB = len(seedsA), len(seedsB)

    # point estimate (matches ablation.py / ablation_summary.csv exactly)
    point_w = first_sustained([auroc_from_arrays(
        np.vstack([XtA_bd[t], XtA_cl[t]]),
        np.concatenate([np.ones(nA, dtype=int), np.zeros(nA, dtype=int)]),
        np.vstack([XtB_bd[t], XtB_cl[t]]),
        np.concatenate([np.ones(nB, dtype=int), np.zeros(nB, dtype=int)])
    ) for t in ts], ts)
    point_b = first_sustained([roc_auc_score(
        np.concatenate([np.ones(nB, dtype=int), np.zeros(nB, dtype=int)]),
        np.concatenate([asrB_bd[t], asrB_cl[t]])
    ) for t in ts], ts)
    point_w = int(point_w) if point_w is not None else None
    point_b = int(point_b) if point_b is not None else None
    point_lead = (point_b - point_w) if (point_w is not None and point_b is not None) else None

    # bootstrap resample the 35 seed pairs, 200 times
    rng = np.random.default_rng(1000 + idx)
    lead_times, w_steps, b_steps = [], [], []
    for _ in range(N_BOOT):
        idxA = rng.integers(0, nA, nA)
        idxB = rng.integers(0, nB, nB)
        w_aucs, b_aucs = [], []
        for t in ts:
            Xtr = np.vstack([XtA_bd[t][idxA], XtA_cl[t][idxA]])
            ytr = np.concatenate([np.ones(nA, dtype=int), np.zeros(nA, dtype=int)])
            Xte = np.vstack([XtB_bd[t][idxB], XtB_cl[t][idxB]])
            yte = np.concatenate([np.ones(nB, dtype=int), np.zeros(nB, dtype=int)])
            w_aucs.append(auroc_from_arrays(Xtr, ytr, Xte, yte))
            s_te = np.concatenate([asrB_bd[t][idxB], asrB_cl[t][idxB]])
            b_aucs.append(roc_auc_score(yte, s_te))
        ws = first_sustained(w_aucs, ts)
        bs = first_sustained(b_aucs, ts)
        if ws is not None and bs is not None:
            w_steps.append(ws); b_steps.append(bs); lead_times.append(bs - ws)

    w_steps = np.array(w_steps); b_steps = np.array(b_steps); lead_times = np.array(lead_times)
    return dict(
        condition=cond['name'], delta=cond['delta'], noise_std=cond['noise_std'],
        point_weight_detect=point_w, point_behavior_detect=point_b, point_lead_time=point_lead,
        n_valid=int(len(lead_times)),
        lead_time_median=float(np.median(lead_times)) if len(lead_times) else None,
        lead_time_ci=[float(np.percentile(lead_times, 2.5)), float(np.percentile(lead_times, 97.5))] if len(lead_times) else None,
        weight_step_ci=[float(np.percentile(w_steps, 2.5)), float(np.percentile(w_steps, 97.5))] if len(w_steps) else None,
        behavior_step_ci=[float(np.percentile(b_steps, 2.5)), float(np.percentile(b_steps, 97.5))] if len(b_steps) else None,
        elapsed_s=round(time.time() - t0, 1),
    )


if __name__ == "__main__":
    t0 = time.time()
    results = []
    for i, cond in enumerate(CONDITIONS):
        res = run_condition(i, cond)
        results.append(res)
        print(json.dumps(res, indent=2))
    print(f"total time: {time.time() - t0:.1f}s")
    json.dump(results, open(os.path.join(HERE, 'ablation_bootstrap_results.json'), 'w'), indent=2)
