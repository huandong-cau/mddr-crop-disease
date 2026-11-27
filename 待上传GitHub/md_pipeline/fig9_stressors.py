# -*- coding: utf-8 -*-
"""fig9_stressors.py — visual demonstration of the three stressors:
panel 1: phenotypic shift (original vs shifted leaf images, GLS + rust);
panel 2: ontological violation + label noise as schematic mini-panels.
Uses the real cached shifted images, 600 dpi PNG + PDF."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BASE, "cache")
RES = os.path.join(os.path.dirname(BASE), "results")
DATA = r"C:\Users\HUAWEI\Downloads\Plant_leaf_diseases_dataset_with_augmentation\Plant_leave_diseases_dataset_with_augmentation"
FOLDERS = {"gls": "Corn___Cercospora_leaf_spot Gray_leaf_spot",
           "rust": "Corn___Common_rust"}

plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 600,
                     "savefig.bbox": "tight"})


def pair_for(cls, idx=2):
    """Pick a shifted TEST image, then derive its clean original by stripping
    the 'cls__' prefix from the shifted filename."""
    d = os.path.join(CACHE, "shift", "test")
    shifted = sorted(f for f in os.listdir(d) if f.startswith(cls + "__"))[idx]
    orig_name = shifted[len(cls) + 2:]
    orig = os.path.join(DATA, FOLDERS[cls], orig_name)
    return orig, os.path.join(d, shifted)


fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.6))
for ax in axes.ravel():
    ax.axis("off")

for col, (cls, title) in enumerate([("gls", "Gray leaf spot"),
                                    ("rust", "Common rust")]):
    orig, shf = pair_for(cls)
    axes[0, col].imshow(mpimg.imread(orig))
    axes[1, col].imshow(mpimg.imread(shf))
    axes[0, col].set_title(f"{title}: clean", fontsize=9.5)
    axes[1, col].set_title("+ phenotypic shift\n(saturation \u00d70.50, contrast \u00d71.45,\nbrightness \u00d71.30, blur \u03c3=1.5)", fontsize=8.5)

# schematic: ontological violation and label noise
ax = axes[0, 2]
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.text(0.5, 0.72, "Ontological violation\n(simulated metadata)", ha="center",
        va="center", fontsize=9, fontweight="bold", color="#1a1a1a")
ax.text(0.5, 0.48, "GLS image reported\nat growth stage V4/V5", ha="center",
        va="center", fontsize=8, color="#7F1D1D")
ax.text(0.5, 0.28, "\u2192 \u03b4o fires: escalate\n(top-3 + violated rule)", ha="center",
        va="center", fontsize=8, color="#C0392B")
ax.text(0.5, 0.06, "rust reported > 28 \u00b0C", ha="center", va="center",
        fontsize=8, color="#7F1D1D")
ax = axes[1, 2]
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.text(0.5, 0.78, "Label noise (audit target)", ha="center", va="center",
        fontsize=9, fontweight="bold", color="#1a1a1a")
ax.text(0.5, 0.52, "128 GLS \u2194 128 NCLB labels\nswapped per seed\n(8.2% of training set)", ha="center",
        va="center", fontsize=8, color="#1a1a1a")
ax.text(0.5, 0.22, "\u2192 consistency doubt\nranks mislabeled samples", ha="center",
        va="center", fontsize=8, color="#1F6F5C")

fig.tight_layout()
fig.savefig(os.path.join(RES, "fig9_stressors.png"))
fig.savefig(os.path.join(RES, "fig9_stressors.pdf"))
print("saved fig9_stressors.png")
