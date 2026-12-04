# -*- coding: utf-8 -*-
"""compare_extra.py — fill the comparison gaps:
(a) significance tests for escalation precision (MDDR vs threshold), the audit
    (consistency vs random), and shift-set incorrect actions (MDDR vs std);
(b) two additional OOD-score baselines we cite but never implement:
    temperature-scaled MSP and the energy score, computed from cached heads."""
import json
import os

import numpy as np
import torch

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BASE, "cache")
RES = os.path.join(os.path.dirname(BASE), "results")
SEEDS = list(range(1, 11))
STAGE = ["V4", "V5", "V6", "V7", "VT", "R1"]
IDX_GLS, IDX_RUST = 0, 3


def auroc(pos, neg):
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    s = np.concatenate([pos, neg])
    o = np.argsort(s)
    r = np.empty_like(o)
    r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def wilcoxon_paired(a, b):
    d = np.array(a) - np.array(b)
    nz = d != 0
    dd = d[nz]
    if len(dd) == 0:
        return None, None
    o = np.argsort(np.abs(dd))
    r = np.empty(len(dd))
    r[o] = np.arange(1, len(dd) + 1)
    wp = r[dd > 0].sum()
    wn = r[dd < 0].sum()
    W = min(wp, wn)
    k = int(min((dd < 0).sum(), (dd > 0).sum()))
    m = len(dd)
    from math import comb
    p = 2 * sum(comb(m, i) for i in range(0, k + 1)) / (2 ** m)
    return W, p


def main():
    meta = json.load(open(os.path.join(CACHE, "meta_test.json"), encoding="utf-8"))
    split = json.load(open(os.path.join(CACHE, "split.json"), encoding="utf-8"))
    names = [it["name"] for it in split["test"]]
    stages = [meta[nm]["stage"] for nm in names]
    temps = [meta[nm]["temp_c"] for nm in names]
    lab = np.load(os.path.join(CACHE, "lab_test.npy"))

    mddr_prec, thr_prec = [], []
    mddr_shift, std_shift = [], []
    audit_prec = []
    ood_dec = json.load(open(os.path.join(CACHE, "ood_decisions.json")))
    for s in SEEDS:
        d = ood_dec[str(s)]
        mddr_shift.append(d["incorrect_mddr_rate"])
        std_shift.append(d["incorrect_std_rate"])

    out = {}
    # (a3) shift-set incorrect actions MDDR vs std
    W, p = wilcoxon_paired(mddr_shift, std_shift)
    out["shift_incorrect_mddr_vs_std"] = {"W": W, "p": p,
                                          "mddr": float(np.mean(mddr_shift)),
                                          "std": float(np.mean(std_shift))}

    # (a1) escalation precision MDDR vs threshold: recompute threshold per seed
    for s in SEEDS:
        outd = os.path.join(CACHE, f"seed{s}")
        md = json.load(open(os.path.join(outd, "mddr.json")))
        mddr_prec.append(md["mddr"]["escalation_precision"])
        ens = np.load(os.path.join(outd, "probs_ens_test.npy")).mean(0)
        top1 = ens.argmax(1)
        wrong = top1 != lab
        viol = np.zeros(len(top1), dtype=bool)
        for i, (t, sg, tp) in enumerate(zip(top1, stages, temps)):
            if t == IDX_GLS and STAGE.index(sg) < STAGE.index("V6"):
                viol[i] = True
            if t == IDX_RUST and tp > 28.0:
                viol[i] = True
        msp = ens.max(1)
        ev = np.load(os.path.join(outd, "probs_ens_val_shift.npy")).mean(0)
        lv = np.load(os.path.join(CACHE, "lab_val_shift.npy"))
        err_v = ev.argmax(1) != lv
        msp_v = ev.max(1)
        best_j, best_t = -1, 0.5
        for t in np.unique(msp_v):
            pe = msp_v < t
            tpr = (pe & err_v).sum() / max(1, err_v.sum())
            fpr = (pe & ~err_v).sum() / max(1, (~err_v).sum())
            j = tpr - fpr
            if j > best_j:
                best_j, best_t = j, t
        esc = msp < best_t
        warranted = esc & (wrong | viol)
        thr_prec.append(float(warranted.sum() / max(1, esc.sum())))
    W, p = wilcoxon_paired(mddr_prec, thr_prec)
    out["esc_precision_mddr_vs_thr"] = {"W": W, "p": p,
                                        "mddr": float(np.mean(mddr_prec)),
                                        "thr": float(np.mean(thr_prec))}

    # (a2) audit precision vs random baseline (one-sample sign against 0.0973)
    rnd = 278 / 2856
    for s in SEEDS:
        no = os.path.join(CACHE, f"noise_seed{s}")
        ens = np.load(os.path.join(no, "probs_ens_train.npy")).mean(0)
        labn = np.load(os.path.join(no, "noise_lab_train.npy"))
        labt = np.load(os.path.join(CACHE, "lab_train.npy"))
        flipped = labn != labt
        feat = np.load(os.path.join(CACHE, "feat_train.npy"))
        cent = np.stack([feat[labn == c].mean(0) for c in range(4)])
        d_own = np.linalg.norm(feat - cent[labn], axis=1)
        dall = np.stack([np.linalg.norm(feat - cent[c], axis=1) for c in range(4)]).T
        dall.sort(axis=1)
        c = d_own - 0.5 * dall[:, 1]
        o = np.argsort(-c)
        audit_prec.append(flipped[o[:100]].mean())
    diff = np.array(audit_prec) - rnd
    k = int((diff > 0).sum())
    from math import comb
    p_sign = sum(comb(10, i) for i in range(k, 11)) / (2 ** 10)
    out["audit_vs_random"] = {"seeds_above": k, "p_sign": p_sign,
                              "audit": float(np.mean(audit_prec)),
                              "random": rnd}

    # (b) temperature scaling + energy score OOD AUROC
    tscale, energy = [], []
    for s in SEEDS:
        outd = os.path.join(CACHE, f"seed{s}")
        sd = torch.load(os.path.join(outd, "std.pt"), map_location="cpu",
                        weights_only=True)
        wrap = torch.nn.Module()
        wrap.net = torch.nn.Linear(2048, 4)
        wrap.load_state_dict(sd)
        head = wrap.net
        ft = torch.tensor(np.load(os.path.join(CACHE, "feat_test.npy")),
                          dtype=torch.float32)
        fs = torch.tensor(np.load(os.path.join(CACHE, "feat_test_shift.npy")),
                          dtype=torch.float32)
        fv = torch.tensor(np.load(os.path.join(CACHE, "feat_val.npy")),
                          dtype=torch.float32)
        lv = torch.tensor(np.load(os.path.join(CACHE, "lab_val.npy")))
        with torch.no_grad():
            lg_t = head(ft)
            lg_s = head(fs)
            lg_v = head(fv)
        # temperature by NLL on val shift
        best_T, best_nll = 1.0, float("inf")
        for T in [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]:
            nll = torch.nn.functional.cross_entropy(lg_v / T, lv).item()
            if nll < best_nll:
                best_nll, best_T = nll, T
        p_t = torch.softmax(lg_t / best_T, 1).max(1).values.numpy()
        p_s = torch.softmax(lg_s / best_T, 1).max(1).values.numpy()
        e_t = (-best_T * torch.logsumexp(lg_t / best_T, 1)).numpy()
        e_s = (-best_T * torch.logsumexp(lg_s / best_T, 1)).numpy()
        # MSP is an in-distribution-ness score: OOD-ness = 1 - MSP
        tscale.append(auroc(1 - p_s, 1 - p_t))
        energy.append(auroc(e_s, e_t))
    out["temp_scaled_msp"] = {"mean": float(np.mean(tscale)),
                              "std": float(np.std(tscale))}
    out["energy_score"] = {"mean": float(np.mean(energy)),
                           "std": float(np.std(energy))}
    mddr_auc = []
    for s in SEEDS:
        sc = json.load(open(os.path.join(CACHE, f"seed{s}", "mddr.json")))["scores"]
        mddr_auc.append(auroc(np.array(sc["mddr_e_test_shift"]),
                              np.array(sc["mddr_e_test"])))
    W, p = wilcoxon_paired(energy, mddr_auc)
    out["energy_vs_mddr"] = {"W": W, "p": p}
    W, p = wilcoxon_paired(tscale, mddr_auc)
    out["temp_vs_mddr"] = {"W": W, "p": p}

    json.dump(out, open(os.path.join(RES, "compare_extra.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
