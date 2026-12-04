# -*- coding: utf-8 -*-
"""fig10_case_panel.py — qualitative decision panel: six real test images with the
action MDDR takes for each (seed 1). ACT / ESCALATE / RE-IMAGE, with reasons."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BASE, "cache")
SHIFT_DIR = os.path.join(CACHE, "shift", "test")
SEED = os.path.join(CACHE, "seed1")
RES = os.path.join(os.path.dirname(BASE), "results")

STAGE = ["V4", "V5", "V6", "V7", "VT", "R1"]
IDX_GLS, IDX_RUST = 0, 3
CLS = ["GLS", "Healthy", "NCLB", "Rust"]

split = json.load(open(os.path.join(CACHE, "split.json"), encoding="utf-8"))
meta = json.load(open(os.path.join(CACHE, "meta_test.json"), encoding="utf-8"))
md = json.load(open(os.path.join(SEED, "mddr.json"), encoding="utf-8"))
tau_e, tau_a = md["tau_e"], md["tau_a"]
probs = np.load(os.path.join(SEED, "probs_ens_test.npy")).mean(0)
d_e = np.array(md["scores"]["mddr_e_test"])
d_a = np.array(md["scores"]["mddr_a_test"])
lab = np.load(os.path.join(CACHE, "lab_test.npy"))

top1 = probs.argmax(1)
conf = probs.max(1)
viol = np.zeros(len(top1), dtype=bool)
for i, it in enumerate(split["test"]):
    m = meta[it["name"]]
    if top1[i] == IDX_GLS and STAGE.index(m["stage"]) < STAGE.index("V6"):
        viol[i] = True
    if top1[i] == IDX_RUST and m["temp_c"] > 28.0:
        viol[i] = True

cases = {"act_ok": [], "act_ok_hl": [], "act_wrong": [],
         "esc_o": [], "esc_e": [], "reimg": []}
for i, it in enumerate(split["test"]):
    ok = top1[i] == lab[i]
    if viol[i]:
        if ok and len(cases["esc_o"]) < 4:
            cases["esc_o"].append(i)
    elif d_e[i] > tau_e:
        if not ok and d_e[i] > tau_e + 0.05 and len(cases["esc_e"]) < 4:
            cases["esc_e"].append(i)
    elif d_a[i] > tau_a:
        if len(cases["reimg"]) < 4:
            cases["reimg"].append(i)
    else:
        if ok and lab[i] != 1 and len(cases["act_ok"]) < 4:
            cases["act_ok"].append(i)
        if ok and lab[i] == 1 and len(cases["act_ok_hl"]) < 2:
            cases["act_ok_hl"].append(i)
        if not ok and len(cases["act_wrong"]) < 2:
            cases["act_wrong"].append(i)

picked = [
    (cases["act_ok"][0], "ACT", "diseased leaf, confident and correct"),
    (cases["act_ok_hl"][0], "ACT", "healthy plant, no action needed"),
    (cases["act_wrong"][0], "ACT (wrong)", "residual risk: confident misclassification"),
    (cases["esc_o"][0], "ESCALATE", "ontological doubt: metadata conflicts with the rule table"),
    (cases["esc_e"][0], "ESCALATE", "epistemic doubt: top-3 differential diagnosis sent"),
    (cases["reimg"][0], "RE-IMAGE", "aleatoric doubt: observation quality too low"),
]


def load_img(idx):
    it = split["test"][idx]
    p = os.path.join(SHIFT_DIR, it["name"].replace("/", "__")) if idx == picked[5][0] else it["path"]
    return Image.open(p).convert("RGB")


def violated_rule(idx):
    m = meta[split["test"][idx]["name"]]
    if top1[idx] == IDX_GLS and STAGE.index(m["stage"]) < STAGE.index("V6"):
        return f"rule: GLS needs stage \u2265 V6; reported {m['stage']}"
    if top1[idx] == IDX_RUST and m["temp_c"] > 28.0:
        return f"rule: rust unlikely > 28 \u00b0C; reported {m['temp_c']:.0f} \u00b0C"
    return ""


def top3_str(idx):
    order = probs[idx].argsort()[::-1][:3]
    return "top-3: " + " / ".join(f"{CLS[c]} {probs[idx][c]:.2f}" for c in order)


fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.0))
for ax, (idx, action, why) in zip(axes.ravel(), picked):
    it = split["test"][idx]
    m = meta[it["name"]]
    ax.imshow(load_img(idx))
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("0.4")
    color = {"ACT": "#1a7a3c", "ACT (wrong)": "#b3242a",
             "ESCALATE": "#b06a00", "RE-IMAGE": "#3353a8"}[action]
    ax.set_title(action, fontsize=13, fontweight="bold", color=color, loc="left", pad=6)
    vr = violated_rule(idx)
    vrline = vr + "\n" if vr else ""
    txt = (f"true: {CLS[lab[idx]]} | predicted: {CLS[top1[idx]]} ({conf[idx]:.2f}) | "
           f"reported: {m['stage']}, {m['temp_c']:.0f} \u00b0C\n"
           f"\u03b4e={d_e[idx]:.2f} (vs \u03c4e={tau_e:.2f})  "
           f"\u03b4a={d_a[idx]:.2f} (vs \u03c4a={tau_a:.2f})\n{vrline}{top3_str(idx)}\n{why}")
    ax.text(0.005, -0.02, txt, transform=ax.transAxes, fontsize=7.6, va="top", ha="left")
    ax.set_axis_off()
plt.tight_layout(pad=1.2)
out = os.path.join(RES, "fig10_case_panel.png")
plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
print("saved", out, os.path.getsize(out) // 1024, "KB")
for idx, action, why in picked:
    it = split["test"][idx]
    print(f"{action:>12} | {it['name'][:40]:<42} | true={CLS[lab[idx]]} pred={CLS[top1[idx]]} conf={conf[idx]:.2f} dE={d_e[idx]:.2f} dA={d_a[idx]:.2f}")
