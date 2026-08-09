import sys, os, time, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

if not os.path.exists(os.path.join(HERE, 'all_checkpoints.csv')):
    raise SystemExit(
        "Missing required input file 'all_checkpoints.csv'. "
        "Run 'python3 run_experiment.py' first (see README.md)."
    )

df = pd.read_csv(os.path.join(HERE, 'all_checkpoints.csv'))
FEATURES = ['max_ballisticity', 'mean_ballisticity', 'max_unit_disp',
            'top_singular_value', 'stable_rank', 'spectral_entropy',
            'step_norm_dispersion', 'max_unit_step_norm']
ts = sorted(df.t.unique())

def build_arrays(sub):
    """Index by seed; each seed has TWO matched trajectories (backdoor True/False)."""
    seeds = sorted(sub.seed.unique())
    Xt_bd = {}   # t -> (n_seeds, n_features) for backdoor=True rows, seed-ordered
    Xt_cl = {}   # t -> (n_seeds, n_features) for backdoor=False rows, seed-ordered
    asr_bd = {}
    asr_cl = {}
    for t in ts:
        st = sub[sub.t == t]
        st_bd = st[st.backdoor == True].set_index('seed').loc[seeds]
        st_cl = st[st.backdoor == False].set_index('seed').loc[seeds]
        Xt_bd[t] = st_bd[FEATURES].values
        Xt_cl[t] = st_cl[FEATURES].values
        asr_bd[t] = st_bd['asr'].values
        asr_cl[t] = st_cl['asr'].values
    return seeds, Xt_bd, Xt_cl, asr_bd, asr_cl

dfA = df[df.rot_seed == 0]
dfB = df[df.rot_seed == 1]
seedsA, XtA_bd, XtA_cl, asrA_bd, asrA_cl = build_arrays(dfA)
seedsB, XtB_bd, XtB_cl, asrB_bd, asrB_cl = build_arrays(dfB)
nA, nB = len(seedsA), len(seedsB)
print(f"nA={nA} nB={nB}")

def auroc_from_arrays(Xtr, ytr, Xte, yte):
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return np.nan
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    clf = LogisticRegression(max_iter=500, C=1.0)
    clf.fit((Xtr - mu) / sd, ytr)
    p = clf.predict_proba((Xte - mu) / sd)[:, 1]
    return roc_auc_score(yte, p)

def first_sustained(vals, sustain=3, thresh=0.85):
    for i in range(len(vals) - sustain + 1):
        w = vals[i:i+sustain]
        if np.all(~np.isnan(w)) and np.all(np.array(w) >= thresh):
            return ts[i]
    return None

t0 = time.time()
rng = np.random.default_rng(42)
n_boot = 200
lead_times, w_steps, b_steps = [], [], []
for b in range(n_boot):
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
    ws = first_sustained(w_aucs)
    bs = first_sustained(b_aucs)
    if ws is not None and bs is not None:
        w_steps.append(ws); b_steps.append(bs); lead_times.append(bs - ws)

print(f"done {n_boot} reps in {time.time()-t0:.1f}s, {len(lead_times)} valid")
w_steps = np.array(w_steps); b_steps = np.array(b_steps); lead_times = np.array(lead_times)
res = dict(
    n_boot=n_boot, n_valid=len(lead_times),
    weight_step_median=float(np.median(w_steps)), weight_step_ci=[float(np.percentile(w_steps,2.5)), float(np.percentile(w_steps,97.5))],
    behavior_step_median=float(np.median(b_steps)), behavior_step_ci=[float(np.percentile(b_steps,2.5)), float(np.percentile(b_steps,97.5))],
    lead_time_median=float(np.median(lead_times)), lead_time_ci=[float(np.percentile(lead_times,2.5)), float(np.percentile(lead_times,97.5))],
)
print(json.dumps(res, indent=2))
json.dump(res, open(os.path.join(HERE, 'bootstrap_results.json'), 'w'), indent=2)
