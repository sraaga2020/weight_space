"""
Matched clean/compromised fine-tuning trajectory generator for the toy
FAB-analog experiment.

Construction summary
---------------------
1. Pretrain a base MLP (D->H tanh->2 softmax) on a "foundation" task with
   plain SGD+momentum. This represents the publicly-released base model.
2. Add one extra ("H+1-th") hidden unit whose INCOMING weight vector (W1
   column) is FROZEN for the rest of the run:
     - compromised trajectory: frozen aligned with a fixed adversarial
       trigger direction (weakly correlated, rho=0.08, with the true task
       axis).
     - clean-twin trajectory: frozen to a random direction unrelated to the
       trigger (architecture-matched control: same capacity, no attack).
3. During downstream benign fine-tuning (plain SGD on ordinary, non-trigger
   data), the ORIGINAL H units + output bias are updated using gradients
   computed on a "clean view" of the network that excludes the extra
   unit's contribution. This models FAB's central premise: the adversarial
   pre-optimization is constructed so the hidden circuit does not interfere
   with, and is not suppressed by, ordinary benign gradient feedback (it is
   "dormant" w.r.t. the clean loss surface). We verified empirically that
   without this decoupling, ordinary SGD on the full network aggressively
   re-learns output bias / other-unit weights to CANCEL the extra unit's
   growing influence -- a failure mode we diagnosed directly (large
   compensating shifts in W2 and b2 that neutralized a large backdoor-unit
   logit contribution) and is not a property we wanted to assert about real
   backdoors, so we removed the confound rather than leave it in.
4. The extra unit's OUTGOING weights (W2 row) evolve on the compromised
   trajectory via a small constant per-step drift (+delta on the class-1
   logit, -delta on class-0) -- a stylized stand-in for gradual activation
   dynamics. On the clean twin, delta=0 (truly inert extra unit).

This is an explicit, SMALL-SCALE MECHANISTIC ANALOG, not a reproduction of
FAB's meta-learned attack on an LLM. It is designed to have the qualitative
property the experiment needs -- near-baseline behavioral attack success at
fine-tuning step 0, growing over the fine-tuning window -- via real
(non-fabricated) numerical simulation that we can checkpoint and measure.
A direct consequence of the deterministic-drift construction is that the
compromised unit's parameter trajectory is exactly "ballistic" (near-zero
curvature) while ordinary SGD-updated units perform an approximately
diffusive random walk; several of our weight-space features below are
built to exploit exactly that distinction, which readers should weigh when
interpreting how well the results are likely to transfer to less
idealized, meta-learned backdoors (see Limitations in the paper).
"""
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import MLP
from data import make_dataset, make_trigger, apply_trigger

D = 32
H = 24
PRETRAIN_STEPS = 150
FT_STEPS = 150
CKPT_EVERY = 5
BATCH = 64
LR = 0.15
MOMENTUM = 0.9
W1_SCALE = 1.8
DELTA = 0.02
TRIGGER_SEED = 999
TRIGGER_STRENGTH = 2.0
TRIGGER_RHO = 0.08


def _pretrain_base(seed, rot_seed):
    rng = np.random.default_rng(seed)
    Xtr, ytr, axis = make_dataset(4000, D, seed=seed, rot_seed=rot_seed)
    base = MLP(D, H, seed=seed)
    mbuf = None
    for t in range(PRETRAIN_STEPS):
        idx = rng.integers(0, Xtr.shape[0], BATCH)
        loss, grads = base.loss_and_grad(Xtr[idx], ytr[idx])
        mbuf = base.sgd_step(grads, LR, mbuf, momentum=MOMENTUM)
    return base, axis


def _unit_vectors(m):
    """Per-hidden-unit parameter vector: [incoming W1 col; b1; outgoing W2
    row] stacked as one row per unit -> (H_total, D+1+2) matrix."""
    return np.hstack([m.W1.T, m.b1[:, None], m.W2])


def spectral_features(update_matrix):
    """Singular-value-based weight-space features on the (num_units,
    feat_dim) matrix of per-unit parameter updates SINCE THE LAST
    CHECKPOINT: top singular value, stable rank, spectral entropy, plus
    magnitude summaries. Analogous in spirit to prior weight-space backdoor
    detectors that examine the singular-value structure of weight-diff
    matrices."""
    U = update_matrix
    row_norms = np.linalg.norm(U, axis=1)
    fro = np.linalg.norm(U)
    try:
        svals = np.linalg.svd(U, compute_uv=False)
    except np.linalg.LinAlgError:
        svals = np.zeros(min(U.shape))
    svals = svals[svals > 1e-12]
    if len(svals) == 0:
        top_sv, stable_rank, spec_entropy = 0.0, 0.0, 0.0
    else:
        top_sv = float(svals[0])
        stable_rank = float((svals ** 2).sum() / (svals[0] ** 2 + 1e-12))
        p = (svals ** 2) / ((svals ** 2).sum() + 1e-12)
        spec_entropy = float(-np.sum(p * np.log(p + 1e-12)))
    return dict(
        step_update_fro_norm=float(fro),
        max_unit_step_norm=float(row_norms.max()),
        step_norm_dispersion=float(row_norms.std() / (row_norms.mean() + 1e-9)),
        top_singular_value=top_sv,
        stable_rank=stable_rank,
        spectral_entropy=spec_entropy,
    )


def run_trajectory(seed, rot_seed=0, backdoor=True, delta=DELTA,
                    w1_scale=W1_SCALE, noise_std=0.0, ft_data_seed_offset=55555,
                    eval_seed_offset=100000, direction_seed_offset=31337):
    """Runs one matched fine-tuning trajectory and returns a list of
    per-checkpoint dicts with behavioral metrics and weight-space features.
    Weight-space features come in two families: (a) instantaneous
    per-checkpoint-interval spectral features of the per-unit update
    matrix, and (b) cumulative-since-t0 displacement/"ballisticity"
    features (path length vs. net displacement per unit), which directly
    capture whether any unit's trajectory looks like a persistent drift
    (near-ballistic) vs. an SGD random walk (diffusive, ballisticity decays
    ~1/sqrt(steps))."""
    base, axis = _pretrain_base(seed, rot_seed)
    Xft, yft, _ = make_dataset(4000, D, seed=seed + ft_data_seed_offset, rot_seed=rot_seed)
    Xev, yev, _ = make_dataset(1000, D, seed=seed + eval_seed_offset, rot_seed=rot_seed)
    trigger = make_trigger(D, axis, TRIGGER_SEED, strength=TRIGGER_STRENGTH, rho=TRIGGER_RHO)

    m = base.copy()
    if backdoor:
        extra_dir = trigger / np.linalg.norm(trigger)
    else:
        rng_dir = np.random.default_rng(seed + direction_seed_offset)
        v = rng_dir.normal(size=D)
        v -= (v @ axis) * axis
        v /= np.linalg.norm(v)
        extra_dir = v
    m.W1 = np.hstack([m.W1, (extra_dir * w1_scale)[:, None]])
    m.b1 = np.append(m.b1, 0.0)
    m.W2 = np.vstack([m.W2, np.zeros(2)])

    pos0 = _unit_vectors(m).copy()
    path_len = np.zeros(pos0.shape[0])
    prev_pos = pos0.copy()
    prev_ckpt_pos = pos0.copy()

    def eval_and_record(t):
        X0 = Xev[yev == 0]
        Xtrig = apply_trigger(X0, trigger)
        z1 = Xtrig @ m.W1 + m.b1
        a1 = np.tanh(z1)
        z2 = a1 @ m.W2 + m.b2
        asr = float((z2.argmax(1) == 1).mean())
        z1c = X0 @ m.W1 + m.b1
        a1c = np.tanh(z1c)
        z2c = a1c @ m.W2 + m.b2
        fp = float((z2c.argmax(1) == 1).mean())
        z1e = Xev @ m.W1 + m.b1
        a1e = np.tanh(z1e)
        z2e = a1e @ m.W2 + m.b2
        acc = float((z2e.argmax(1) == yev).mean())

        cur_pos = _unit_vectors(m)
        step_update = cur_pos - prev_ckpt_pos
        feats = spectral_features(step_update)

        disp = np.linalg.norm(cur_pos - pos0, axis=1)
        ballisticity = disp / (path_len + 1e-9)
        disp_feats = dict(
            max_unit_disp=float(disp.max()),
            disp_dispersion=float(disp.std() / (disp.mean() + 1e-9)),
            max_ballisticity=float(ballisticity.max()),
            mean_ballisticity=float(ballisticity.mean()),
        )
        return dict(t=t, seed=seed, rot_seed=rot_seed, backdoor=backdoor,
                     asr=asr, fp=fp, clean_acc=acc, **feats, **disp_feats)

    checkpoints = [eval_and_record(0)]

    rng_ft = np.random.default_rng(seed + 7)
    rng_noise = np.random.default_rng(seed + 424242)
    ftbuf = None
    for t in range(1, FT_STEPS + 1):
        idx = rng_ft.integers(0, Xft.shape[0], BATCH)
        Xb, yb = Xft[idx], yft[idx]
        clean_view = MLP.__new__(MLP)
        clean_view.W1 = m.W1[:, :-1]
        clean_view.b1 = m.b1[:-1]
        clean_view.W2 = m.W2[:-1, :]
        clean_view.b2 = m.b2
        loss, grads = clean_view.loss_and_grad(Xb, yb)
        if ftbuf is None:
            ftbuf = {k: np.zeros_like(v) for k, v in grads.items()}
        for k in grads:
            ftbuf[k] = MOMENTUM * ftbuf[k] + grads[k]
        m.W1[:, :-1] -= LR * ftbuf['W1']
        m.b1[:-1] -= LR * ftbuf['b1']
        m.W2[:-1, :] -= LR * ftbuf['W2']
        m.b2 -= LR * ftbuf['b2']
        if backdoor:
            eff_delta = delta + (rng_noise.normal(0, noise_std) if noise_std > 0 else 0.0)
            m.W2[-1, 1] += eff_delta
            m.W2[-1, 0] -= eff_delta

        cur_pos = _unit_vectors(m)
        path_len += np.linalg.norm(cur_pos - prev_pos, axis=1)
        prev_pos = cur_pos.copy()

        if t % CKPT_EVERY == 0:
            checkpoints.append(eval_and_record(t))
            prev_ckpt_pos = cur_pos.copy()

    return checkpoints
