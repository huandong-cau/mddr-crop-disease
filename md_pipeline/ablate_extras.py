# -*- coding: utf-8 -*-
"""ablate_extras.py — two cheap, cached-only additions:
(a) delta_e weight sensitivity: w in {0.4,0.5,0.6,0.7}, OOD AUROC per seed;
(b) aleatoric-only audit ablation: precision@100 of mean-ensemble-entropy
    ranking on the noise training set.
Output: results/ablate_extras.json + printed tables."""
import json
import os

import numpy as np
from sklearn.neighbors import NearestNeighbors

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BASE, "cache")
RES = os.path.join(os.path.dirname(BASE), "results")
SEEDS = list(range(1, 11))


def H(p):
    p = np.clip(p, 1e-12, 1.0)
    return -(p * np.log(p)).sum(-1)


def mi(probs):
    return H(probs.mean(0)) - H(probs).mean(0)


def auroc(pos, neg):
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    s = np.concatenate([pos, neg])
    order = np.argsort(s)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(s) + 1)
    n1 = y.sum()
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def emp_rank(scores, ref):
    """empirical CDF rank of each score within the reference distribution"""
    return np.array([np.mean(ref <= s) for s in scores])


def main():
    feat_train = np.load(os.path.join(CACHE, "feat_train.npy"))
    nn = NearestNeighbors(n_neighbors=5, n_jobs=1)
    nn.fit(feat_train)

    sweep = {w: [] for w in (0.4, 0.5, 0.6, 0.7)}
    sanity = []
    for seed in SEEDS:
        out = os.path.join(CACHE, f"seed{seed}")
        md = json.load(open(os.path.join(out, "mddr.json")))
        sc = md["scores"]
        # validation reference distributions
        pv = np.load(os.path.join(out, "probs_ens_val.npy")).mean(0)
        mi_val = mi(np.load(os.path.join(out, "probs_ens_val.npy")))
        d_val, _ = nn.kneighbors(np.load(os.path.join(CACHE, "feat_val.npy")))
        d_val = d_val.mean(1)
        # test / shift raw scores
        mi_t = np.array(sc["mi_test"])
        mi_s = np.array(sc["mi_test_shift"])
        d_t = np.array(sc["dist_test"])
        d_s = np.array(sc["dist_test_shift"])
        # rank within val distribution
        rmi_t = emp_rank(mi_t, mi_val)
        rmi_s = emp_rank(mi_s, mi_val)
        rd_t = emp_rank(d_t, d_val)
        rd_s = emp_rank(d_s, d_val)
        for w in sweep:
            comb_t = w * rmi_t + (1 - w) * rd_t
            comb_s = w * rmi_s + (1 - w) * rd_s
            sweep[w].append(auroc(comb_s, comb_t))
        sanity.append(auroc(0.6 * rmi_s + 0.4 * rd_s, 0.6 * rmi_t + 0.4 * rd_t))

    # (b) aleatoric-only audit
    ks = [20, 50, 100, 200, 300, 500]
    ale_prec = {k: [] for k in ks}
    for seed in SEEDS:
        out = os.path.join(CACHE, f"noise_seed{seed}")
        ens_tr = np.load(os.path.join(out, "probs_ens_train.npy"))
        lab = np.load(os.path.join(out, "noise_lab_train.npy"))
        true_lab = np.load(os.path.join(CACHE, "lab_train.npy"))
        flipped = lab != true_lab
        ent = H(ens_tr).mean(0)
        order = np.argsort(-ent)
        for k in ks:
            ale_prec[k].append(flipped[order[:k]].mean())

    outj = {
        "weight_sweep": {str(w): {"per_seed": sweep[w],
                                  "mean": float(np.mean(sweep[w])),
                                  "std": float(np.std(sweep[w]))} for w in sweep},
        "sanity_0.6": {"per_seed": sanity, "mean": float(np.mean(sanity)),
                       "std": float(np.std(sanity))},
        "aleatoric_audit": {str(k): {"mean": float(np.mean(ale_prec[k])),
                                     "std": float(np.std(ale_prec[k]))}
                            for k in ks},
    }
    with open(os.path.join(RES, "ablate_extras.json"), "w") as f:
        json.dump(outj, f, indent=1)
    print("=== weight sweep (OOD AUROC, mean+/-SD) ===")
    for w in sweep:
        print(f"  w={w}: {np.mean(sweep[w]):.3f} +/- {np.std(sweep[w]):.3f}")
    print("sanity w=0.6 (should be ~0.790):", f"{np.mean(sanity):.3f}")
    print("=== aleatoric-only audit precision@k ===")
    for k in ks:
        print(f"  @{k}: {np.mean(ale_prec[k]):.3f} +/- {np.std(ale_prec[k]):.3f}")


if __name__ == "__main__":
    main()
