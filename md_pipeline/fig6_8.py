# -*- coding: utf-8 -*-
"""fig6_8.py — three additional evidence figures in the ORIGINAL visual
style (the palette of the pre-restyle figures), 600 dpi for crispness.
  fig6: decision operating curves (MDDR vs MSP-threshold) on deployment set
  fig7: reliability diagrams (calibration) for the four estimators
  fig8: per-seed spread of OOD AUROC and MDDR deployment metrics
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = os.path.dirname(os.path.abspath(__file__))
JT = os.path.dirname(BASE)
CACHE = os.path.join(BASE, "cache")
RES = os.path.join(JT, "results")
SEEDS = list(range(1, 11))
K = 4

# original palette
PAL = {"msp": "#999999", "mc": "#c48a1d", "ens": "#2b5fa8",
       "edl": "#7a4fa3", "mddr": "#c0392b"}
plt.rcParams.update({"font.size": 10, "savefig.dpi": 600, "savefig.bbox": "tight"})


class Head(nn.Module):
    def __init__(self, d=2048, k=K):
        super().__init__()
        self.net = nn.Linear(d, k)

    def forward(self, x):
        return self.net(x)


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


def main():
    with open(os.path.join(RES, "sat_extra.json")) as f:
        extra = json.load(f)

    # ---------------- Fig. 6: decision operating curves ----------------
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    tau_m = extra["tau_sensitivity"]
    taus = sorted(tau_m.keys())
    ax.plot([tau_m[t]["escalation"][0] for t in taus],
            [tau_m[t]["incorrect"][0] for t in taus],
            "o-", color=PAL["mddr"], lw=2, ms=4.5, label="MDDR (\u03c4e sweep)")
    # MSP-threshold sweep on deployment set
    esc_m, inc_m = [], []
    for tc in np.round(np.arange(0.55, 0.99, 0.025), 3):
        e_vals, i_vals = [], []
        for seed in SEEDS:
            out = os.path.join(CACHE, f"seed{seed}")
            ens = np.load(os.path.join(out, "probs_ens_test.npy")).mean(0)
            true = np.load(os.path.join(CACHE, "lab_test.npy"))
            esc = ens.max(1) < tc
            act = ~esc
            e_vals.append(esc.mean())
            i_vals.append((act & (ens.argmax(1) != true)).mean())
        esc_m.append(float(np.mean(e_vals)))
        inc_m.append(float(np.mean(i_vals)))
    ax.plot(esc_m, inc_m, "s--", color=PAL["msp"], lw=1.8, ms=4.5,
            label="MSP confidence threshold")
    ax.set_xlabel("Escalation rate")
    ax.set_ylabel("Incorrect autonomous actions")
    ax.legend()
    ax.grid(alpha=0.3, lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig6_decision_curves.png"))
    plt.close(fig)

    # ---------------- Fig. 7: reliability diagrams ----------------
    lab = np.load(os.path.join(CACHE, "lab_test.npy"))
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 7.0))
    names = [("std", "probs_std_test"), ("mc", "probs_mc_test"),
             ("ens", "probs_ens_test"), ("edl", "probs_edl_test")]
    labels = {"std": "Standard CNN", "mc": "MC-Dropout",
              "ens": "Deep ensemble", "edl": "Evidential deep learning"}
    ece = json.load(open(os.path.join(RES, "results.json")))["accuracy_ece"]
    bins = np.linspace(0, 1, 16)
    for ax, (nm, key) in zip(axes.ravel(), names):
        accs = [[] for _ in range(15)]
        for seed in SEEDS:
            p = np.load(os.path.join(CACHE, f"seed{seed}", f"{key}.npy"))
            if p.ndim == 3:
                p = p.mean(0)
            conf = p.max(1)
            acc = (p.argmax(1) == lab).astype(float)
            for bi in range(15):
                m = (conf > bins[bi]) & (conf <= bins[bi + 1])
                if m.sum() > 0:
                    accs[bi].append(float(acc[m].mean()))
        mean_acc = [np.mean(a) if a else np.nan for a in accs]
        centers = (bins[:-1] + bins[1:]) / 2
        ax.plot([0, 1], [0, 1], ":", color="#666666", lw=1.0)
        ax.plot(centers, mean_acc, "o-", color=PAL.get(nm, "#333333"),
                ms=4.5, lw=1.8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"{labels[nm]}  (ECE {ece[nm]['ece'][0]:.3f})")
        ax.grid(alpha=0.3, lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig7_reliability.png"))
    plt.close(fig)

    # ---------------- Fig. 8: per-seed spread ----------------
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0))
    # (a) OOD AUROC per seed per method
    ax = axes[0]
    method_keys = [("msp", "probs_std_test"), ("mc", "probs_mc_test"),
                   ("ens", "probs_ens_test"), ("edl", "probs_edl_test"),
                   ("mddr", None)]
    for x_pos, (nm, key) in enumerate(method_keys):
        vals = []
        for seed in SEEDS:
            out = os.path.join(CACHE, f"seed{seed}")
            if nm == "mddr":
                md = json.load(open(os.path.join(out, "mddr.json")))
                a = np.array(md["scores"]["mddr_e_test"])
                b = np.array(md["scores"]["mddr_e_test_shift"])
            elif nm == "edl":
                m = Head()
                m.load_state_dict(torch.load(os.path.join(out, "edl.pt"),
                                             map_location="cpu"))
                m.eval()
                with torch.no_grad():
                    u_test, u_shift = [], []
                    for sub, holder in (("test", u_test),
                                        ("test_shift", u_shift)):
                        X = torch.from_numpy(
                            np.load(os.path.join(CACHE, f"feat_{sub}.npy")))
                        ev = F.softplus(m(X)) + 1.0
                        u = (K / (ev + 1).sum(1)).detach().numpy().reshape(-1)
                        holder.append(u)
                a = np.concatenate(u_test)
                b = np.concatenate(u_shift)
            else:
                p = np.load(os.path.join(out, f"{key}.npy"))
                ps = np.load(os.path.join(out, f"{key.replace('test', 'test_shift')}.npy"))
                if p.ndim == 3:
                    p = p.mean(0)
                    ps = ps.mean(0)
                if nm == "msp":
                    a, b = 1 - p.max(1), 1 - ps.max(1)
                else:
                    a, b = mi(p), mi(ps)
            b1 = np.asarray(b).ravel()
            a1 = np.asarray(a).ravel()
            vals.append(auroc(b1, a1))
        print("panel-a", nm, "ok")
        jitter = np.random.RandomState(x_pos).normal(0, 0.035, len(vals))
        ax.plot(np.full(len(vals), x_pos) + jitter, vals, "o", ms=4.5,
                color=PAL[nm], alpha=0.75)
        ax.plot([x_pos], [np.mean(vals)], "D", ms=7, color=PAL[nm],
                mec="white", mew=1.0)
    ax.set_xticks(range(len(method_keys)))
    ax.set_xticklabels(["MSP", "MC-MI", "Ens-MI", "EDL-u", "MDDR \u03b4e"])
    ax.set_ylabel("OOD AUROC per seed")
    ax.set_ylim(0.2, 1.0)
    ax.grid(alpha=0.3, lw=0.6)
    ax.set_title("OOD detection, 10 seeds")
    # (b) MDDR deployment metrics per seed
    ax = axes[1]
    met = {"validity": "agronomic_validity", "incorrect": "unnecessary_rate",
           "esc_prec": "escalation_precision"}
    for x_pos, (lab_, key) in enumerate(met.items()):
        vals = []
        for seed in SEEDS:
            md = json.load(open(os.path.join(CACHE, f"seed{seed}", "mddr.json")))
            vals.append(md["mddr"][key])
        jitter = np.random.RandomState(x_pos).normal(0, 0.035, len(vals))
        ax.plot(np.full(len(vals), x_pos) + jitter, vals, "o", ms=4.5,
                color=PAL["mddr"], alpha=0.75)
        ax.plot([x_pos], [np.mean(vals)], "D", ms=7, color=PAL["mddr"],
                mec="white", mew=1.0)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Agronomic\nvalidity", "Incorrect\nactions",
                        "Escalation\nprecision"])
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3, lw=0.6)
    ax.set_title("MDDR deployment metrics, 10 seeds")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig8_seed_spread.png"))
    plt.close(fig)
    print("saved fig6, fig7, fig8")


if __name__ == "__main__":
    main()
