# -*- coding: utf-8 -*-
"""sat_extra_experiments.py
(a) Confidence-threshold abstention baseline (MSP): a standard selective-
    prediction rule tuned the same way as tau_e (Youden's J on val_shift
    error detection). Evaluated on the deployment set and the shift set.
(b) tau_e sensitivity sweep on the deployment set.
Outputs: results/sat_extra.json + printed markdown tables."""
import json
import os

import numpy as np

JT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(JT, "md_pipeline", "cache")
RES = os.path.join(JT, "results")
SEEDS = list(range(1, 11))
STAGE = ["V4", "V5", "V6", "V7", "VT", "R1"]
MIN_STAGE = "V6"
RUST_TMAX = 28.0
IDX_GLS, IDX_RUST, IDX_HEALTHY = 0, 3, 1
NAME = ["gls", "healthy", "nclb", "rust"]


def viol_of(top1, meta):
    v = np.zeros(len(top1), dtype=bool)
    for i, (t, m) in enumerate(zip(top1, meta)):
        if t == IDX_GLS and STAGE.index(m["stage"]) < STAGE.index(MIN_STAGE):
            v[i] = True
        if t == IDX_RUST and m["temp_c"] > RUST_TMAX:
            v[i] = True
    return v


def metrics(top1, true, meta, esc):
    n = len(true)
    act = ~esc
    viol = viol_of(top1, meta)
    incorrect = int(np.sum(act & (top1 != true)))
    missed = int(np.sum(act & (top1 == IDX_HEALTHY) & (true != IDX_HEALTHY)))
    warranted = int(np.sum(esc & ((top1 != true) | viol)))
    validity = 1 - int(np.sum(act & viol)) / n
    return {
        "incorrect": incorrect / n,
        "missed": missed / n,
        "escalation": float(esc.mean()),
        "esc_precision": warranted / max(1, int(esc.sum())),
        "validity": validity,
    }


def main():
    split = json.load(open(os.path.join(CACHE, "split.json"), encoding="utf-8"))
    meta_test = json.load(open(os.path.join(CACHE, "meta_test.json"), encoding="utf-8"))
    names = [it["name"] for it in split["test"]]
    meta = [meta_test[nm] for nm in names]

    thr_rows, tau_rows = [], []
    for seed in SEEDS:
        out = os.path.join(CACHE, f"seed{seed}")
        ens = np.load(os.path.join(out, "probs_ens_test.npy")).mean(0)
        ens_s = np.load(os.path.join(out, "probs_ens_test_shift.npy")).mean(0)
        ens_vs = np.load(os.path.join(out, "probs_ens_val_shift.npy")).mean(0)
        true = np.load(os.path.join(CACHE, "lab_test.npy"))
        true_s = np.load(os.path.join(CACHE, "lab_test_shift.npy"))
        lab_vs = np.load(os.path.join(CACHE, "lab_val_shift.npy"))

        # ---- (a) confidence-threshold baseline: tune tau_c on val_shift ----
        conf_vs = ens_vs.max(1)
        err_vs = ens_vs.argmax(1) != lab_vs
        best_j, best_tau = -1.0, 0.5
        for t in np.linspace(0.05, 0.95, 91):
            flag = conf_vs < t          # low confidence -> escalate
            if flag.sum() == 0 or err_vs.sum() == 0:
                continue
            tpr = (flag & err_vs).sum() / err_vs.sum()
            fpr = (flag & ~err_vs).sum() / (~err_vs).sum()
            if tpr - fpr > best_j:
                best_j, best_tau = tpr - fpr, float(t)

        esc = ens.max(1) < best_tau
        m_dep = metrics(ens.argmax(1), true, meta, esc)
        # wrong spray (healthy): acted, predicted disease, truth healthy
        m_dep["wrong_spray"] = float(np.sum((~esc) & (ens.argmax(1) != IDX_HEALTHY)
                                            & (true == IDX_HEALTHY))) / len(true)
        # top-3 recall
        t3 = np.mean([true[i] in ens[i].argsort()[-3:] for i in range(len(true))])
        m_dep["top3"] = float(t3)
        top1s = ens_s.argmax(1)
        esc_s = ens_s.max(1) < best_tau
        act_s = ~esc_s
        viol_s = viol_of(top1s, meta)
        n_s = len(true_s)
        m_shift = {
            "incorrect": float(np.sum(act_s & (top1s != true_s))) / n_s,
            "escalation": float(esc_s.mean()),
            "esc_precision": float(np.sum(esc_s & ((top1s != true_s) | viol_s))
                                   / max(1, int(esc_s.sum()))),
            "validity": 1 - float(np.sum(act_s & viol_s)) / n_s,
        }
        thr_rows.append({"seed": seed, "tau_conf": best_tau,
                         "deploy": m_dep, "shift": m_shift})

        # ---- (b) tau_e sensitivity on the deployment set ----
        md = json.load(open(os.path.join(out, "mddr.json")))
        dE = np.array(md["scores"]["mddr_e_test"])
        top1 = ens.argmax(1)
        viol = viol_of(top1, meta)
        for tau in np.round(np.arange(0.50, 0.96, 0.05), 2):
            esc_t = viol | (dE >= tau)
            mm = metrics(top1, true, meta, esc_t)
            tau_rows.append({"seed": seed, "tau": float(tau), **mm})

    # aggregate
    def agg(rows, key, sub=None):
        vals = [r[key][sub] if sub else r[key] for r in rows]
        return float(np.mean(vals)), float(np.std(vals))

    thr = {
        "tau_conf": agg(thr_rows, "tau_conf"),
        "deploy_incorrect": agg(thr_rows, "deploy", "incorrect"),
        "deploy_missed": agg(thr_rows, "deploy", "missed"),
        "deploy_escalation": agg(thr_rows, "deploy", "escalation"),
        "deploy_esc_precision": agg(thr_rows, "deploy", "esc_precision"),
        "deploy_validity": agg(thr_rows, "deploy", "validity"),
        "deploy_top3": agg(thr_rows, "deploy", "top3"),
        "deploy_wrong_spray": agg(thr_rows, "deploy", "wrong_spray"),
        "shift_incorrect": agg(thr_rows, "shift", "incorrect"),
        "shift_escalation": agg(thr_rows, "shift", "escalation"),
        "shift_esc_precision": agg(thr_rows, "shift", "esc_precision"),
        "shift_validity": agg(thr_rows, "shift", "validity"),
    }
    taus = {}
    for tau in sorted(set(r["tau"] for r in tau_rows)):
        rows = [r for r in tau_rows if r["tau"] == tau]
        taus[tau] = {
            "escalation": (float(np.mean([r["escalation"] for r in rows])),
                           float(np.std([r["escalation"] for r in rows]))),
            "incorrect": (float(np.mean([r["incorrect"] for r in rows])),
                          float(np.std([r["incorrect"] for r in rows]))),
            "validity": (float(np.mean([r["validity"] for r in rows])),
                         float(np.std([r["validity"] for r in rows]))),
        }
    outj = {"threshold_baseline": thr, "tau_sensitivity": taus}
    with open(os.path.join(RES, "sat_extra.json"), "w") as f:
        json.dump(outj, f, indent=1)

    print("=== Conf-threshold abstention baseline (mean±SD over 10 seeds) ===")
    print(f"tau_conf = {thr['tau_conf'][0]:.3f}±{thr['tau_conf'][1]:.3f}")
    for k in ("deploy_incorrect", "deploy_missed", "deploy_escalation",
              "deploy_esc_precision", "deploy_validity", "deploy_top3",
              "deploy_wrong_spray", "shift_incorrect", "shift_escalation",
              "shift_esc_precision", "shift_validity"):
        print(f"{k}: {thr[k][0]:.3f}±{thr[k][1]:.3f}")
    print("\n=== tau_e sensitivity (deployment set) ===")
    print("| tau_e | Escalation | Incorrect | Validity |")
    for tau, v in taus.items():
        print(f"| {tau:.2f} | {v['escalation'][0]:.3f}±{v['escalation'][1]:.3f} "
              f"| {v['incorrect'][0]:.3f}±{v['incorrect'][1]:.3f} "
              f"| {v['validity'][0]:.3f}±{v['validity'][1]:.3f} |")


if __name__ == "__main__":
    main()
