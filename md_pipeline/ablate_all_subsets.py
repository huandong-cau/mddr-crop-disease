# -*- coding: utf-8 -*-
"""ablate_all_subsets.py — complete leave-one-out ablation (all 7 subsets):
(a) audit: every subset of {consistency, epistemic, aleatoric} doubts,
    equal-weight percentile-rank combination, precision@100 on noisy train;
(b) policy: every subset of {delta_o, delta_e, delta_a} triggers in AGCR,
    deployment metrics per variant.
Output: results/ablate_subsets.json + printed tables."""
import json
import os

import numpy as np
from sklearn.neighbors import NearestNeighbors

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BASE, "cache")
RES = os.path.join(os.path.dirname(BASE), "results")
SEEDS = list(range(1, 11))
STAGE = ["V4", "V5", "V6", "V7", "VT", "R1"]
IDX_GLS, IDX_RUST, IDX_HEALTHY = 0, 3, 1
SUBSETS = ["c", "e", "a", "ce", "ca", "ea", "cea"]
POLICY_SUBSETS = ["o", "e", "a", "oe", "oa", "ea", "oea"]


def H(p):
    p = np.clip(p, 1e-12, 1.0)
    return -(p * np.log(p)).sum(-1)


def mi(probs):
    return H(probs.mean(0)) - H(probs).mean(0)


def viol_of(top1, meta):
    v = np.zeros(len(top1), dtype=bool)
    for i, (t, m) in enumerate(zip(top1, meta)):
        if t == IDX_GLS and STAGE.index(m["stage"]) < STAGE.index("V6"):
            v[i] = True
        if t == IDX_RUST and m["temp_c"] > 28.0:
            v[i] = True
    return v


def main():
    split = json.load(open(os.path.join(CACHE, "split.json"), encoding="utf-8"))
    meta_test = json.load(open(os.path.join(CACHE, "meta_test.json"), encoding="utf-8"))
    names = [it["name"] for it in split["test"]]
    meta = [meta_test[nm] for nm in names]
    feat_train = np.load(os.path.join(CACHE, "feat_train.npy"))
    lab_train = np.load(os.path.join(CACHE, "lab_train.npy"))
    nn = NearestNeighbors(n_neighbors=5, n_jobs=1)
    nn.fit(feat_train)

    audit = {s: [] for s in SUBSETS}
    policy = {s: {k: [] for k in ("validity", "incorrect", "missed",
                                  "escalation", "esc_precision")} for s in POLICY_SUBSETS}

    for seed in SEEDS:
        out = os.path.join(CACHE, f"seed{seed}")
        md = json.load(open(os.path.join(out, "mddr.json")))
        tau_e = float(md["tau_e"])
        tau_a = float(md.get("tau_a", 0.95))
        sc = md["scores"]
        dE = np.array(sc["mddr_e_test"])
        dA = np.array(sc["mddr_a_test"])
        ens = np.load(os.path.join(out, "probs_ens_test.npy")).mean(0)
        top1 = ens.argmax(1)
        true = np.load(os.path.join(CACHE, "lab_test.npy"))
        viol = viol_of(top1, meta)

        # ---------- policy subsets ----------
        trig = {"o": viol, "e": dE >= tau_e, "a": dA >= tau_a}
        for s in POLICY_SUBSETS:
            esc = np.zeros(len(top1), dtype=bool)
            for ch in s:
                esc |= trig[ch]
            act = ~esc
            incorrect = (act & (top1 != true)).sum() / len(true)
            missed = (act & (top1 == IDX_HEALTHY) & (true != IDX_HEALTHY)).sum() / len(true)
            validity = 1 - (act & viol).sum() / len(true)
            warranted = esc & ((top1 != true) | viol)
            policy[s]["incorrect"].append(incorrect)
            policy[s]["missed"].append(missed)
            policy[s]["validity"].append(validity)
            policy[s]["escalation"].append(float(esc.mean()))
            policy[s]["esc_precision"].append(float(warranted.sum() / max(1, esc.sum())))

        # ---------- audit subsets ----------
        no = os.path.join(CACHE, f"noise_seed{seed}")
        ens_tr = np.load(os.path.join(no, "probs_ens_train.npy"))
        lab_n = np.load(os.path.join(no, "noise_lab_train.npy"))
        flipped = lab_n != lab_train
        # consistency doubt (centroids from NOISY labels)
        cent = np.stack([feat_train[lab_n == c].mean(0) for c in range(4)])
        d_own = np.linalg.norm(feat_train - cent[lab_n], axis=1)
        d_all = np.stack([np.linalg.norm(feat_train - cent[c], axis=1)
                          for c in range(4)]).T
        d_all.sort(axis=1)
        cons = d_own - 0.5 * d_all[:, 1]
        # epistemic on train
        m_tr = mi(ens_tr)
        dd, _ = nn.kneighbors(feat_train)
        dist = dd.mean(1)
        # aleatoric on train
        ale = H(ens_tr).mean(0)
        # percentile-rank each signal within the train set
        def rk(x):
            return np.array([np.mean(x <= v) for v in x])
        sig = {"c": rk(cons), "e": rk(0.6 * rk(m_tr) + 0.4 * rk(dist)),
               "a": rk(ale)}
        for s in SUBSETS:
            score = np.mean([sig[ch] for ch in s], axis=0)
            order = np.argsort(-score)
            audit[s].append(flipped[order[:100]].mean())

    outj = {"audit": {}, "policy": {}}
    for s in SUBSETS:
        outj["audit"][s] = {"mean": float(np.mean(audit[s])),
                            "std": float(np.std(audit[s]))}
    for s in POLICY_SUBSETS:
        outj["policy"][s] = {}
        for k in policy[s]:
            outj["policy"][s][k] = {"mean": float(np.mean(policy[s][k])),
                                    "std": float(np.std(policy[s][k]))}
    with open(os.path.join(RES, "ablate_subsets.json"), "w") as f:
        json.dump(outj, f, indent=1)

    print("=== audit precision@100 (all subsets) ===")
    for s in SUBSETS:
        print(f"  {s:>4}: {outj['audit'][s]['mean']:.3f} +/- {outj['audit'][s]['std']:.3f}")
    print("=== policy subsets (validity | incorrect | missed | escalation | esc_prec) ===")
    for s in POLICY_SUBSETS:
        p = outj["policy"][s]
        print(f"  {s:>4}: v={p['validity']['mean']:.3f} inc={p['incorrect']['mean']:.3f} "
              f"miss={p['missed']['mean']:.3f} esc={p['escalation']['mean']:.3f} "
              f"prec={p['esc_precision']['mean']:.3f}")


if __name__ == "__main__":
    main()
