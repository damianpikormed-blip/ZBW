# postproc_ir150_plots_and_residuals.py
# Requires: numpy, matplotlib
import csv
import math
import numpy as np
import matplotlib.pyplot as plt

PLANCK_FILE = "zmg_cl_ir150_planck_V_series.csv"  # idx,alpha,q,V
UV54_FILE = "zmg_cl_ir150_uv54_V_series.csv"      # node,q,V

# ---- helpers ----
def linear_fit_q2(y, q):
    q2 = q**2
    X = np.stack([np.ones_like(q2), q2], axis=1)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta  # [a0, c1]; y ≈ a0 + c1 q^2

def group_planck_rows(rows):
    groups = {}
    for idx, alpha, q, V in rows:
        key = (int(idx), float(alpha))
        groups.setdefault(key, {"q": [], "V": []})
        groups[key]["q"].append(q); groups[key]["V"].append(V)
    for k in groups:
        groups[k]["q"] = np.array(groups[k]["q"], dtype=np.float64)
        groups[k]["V"] = np.array(groups[k]["V"], dtype=np.float64)
    return groups

def group_uv_rows(rows):
    groups = {}
    for node, q, V in rows:
        key = int(node)
        groups.setdefault(key, {"q": [], "V": []})
        groups[key]["q"].append(q); groups[key]["V"].append(V)
    for k in groups:
        groups[k]["q"] = np.array(groups[k]["q"], dtype=np.float64)
        groups[k]["V"] = np.array(groups[k]["V"], dtype=np.float64)
    return groups

def read_planck_file(path):
    rows = []
    with open(path, "r", newline="") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            idx, alpha, q, V = row
            rows.append((int(float(idx)), float(alpha), float(q), float(V)))
    return rows

def read_uv_file(path):
    rows = []
    with open(path, "r", newline="") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            node, q, V = row
            rows.append((int(float(node)), float(q), float(V)))
    return rows

# ---- load data ----
planck_rows = read_planck_file(PLANCK_FILE)
uv_rows = read_uv_file(UV54_FILE)

planck = group_planck_rows(planck_rows)
uv = group_uv_rows(uv_rows)

# ---- pick one Planck point for plots (idx=0, smallest alpha) ----
# find the smallest (idx, alpha) present
first_key = sorted(planck.keys(), key=lambda k: (k[0], k[1]))[0]
q = planck[first_key]["q"]
V = planck[first_key]["V"]
q2 = q**2

# linear fit on V vs q^2
a0, c1 = linear_fit_q2(V, q)
V_fit_lin = a0 + c1*q2

# reference IR line with <r^2>=1.5 => c1_ref = -<r^2>/6 = -0.25
c1_ref = -1.5/6.0
V_ref = 1.0 + c1_ref*q2

# ---- plot 1: V(q) vs q^2 with linear fit ----
plt.figure(figsize=(6,4))
plt.plot(q2, V, 'o', ms=3, label="V(q) data")
plt.plot(q2, V_fit_lin, '-', lw=2, label=f"Linear fit (c1={c1:.6f})")
plt.xlabel("q^2 [1/λ̄_C^2]")
plt.ylabel("Visibility V")
plt.title(f"Planck point idx={first_key[0]}, α={first_key[1]}")
plt.legend()
plt.tight_layout()
plt.savefig("ir150_V_vs_q2_fit.png", dpi=180)
plt.close()

# ---- plot 2: 'F(q) vs q^2' in IR using V≈|F| with IR model overlay ----
plt.figure(figsize=(6,4))
plt.plot(q2, V, 'o', ms=3, label="V≈F (IR data)")
plt.plot(q2, V_ref, '-', lw=2, label="1 - q^2⟨r^2⟩/6 with ⟨r^2⟩=1.5")
plt.xlabel("q^2 [1/λ̄_C^2]")
plt.ylabel("F (IR)")
plt.title("IR comparison: data vs 1 - q^2⟨r^2⟩/6")
plt.legend()
plt.tight_layout()
plt.savefig("ir150_F_vs_q2_IR_model.png", dpi=180)
plt.close()

# ---- residual tables from V-series (planck and uv): r2_slope vs target 1.5 and F(0)-1 ----
def residuals_from_groups(groups, is_planck=True):
    out = []
    for key, dat in sorted(groups.items(), key=lambda kv: kv[0]):
        q = dat["q"]; V = dat["V"]; q2 = q**2
        a0, c1 = linear_fit_q2(V, q)
        r2_slope = -6.0 * c1
        resid = r2_slope - 1.5
        # Find value at q closest to 0
        i0 = int(np.argmin(np.abs(q)))
        F0_dev = abs(V[i0] - 1.0)
        if is_planck:
            idx, alpha = key
            out.append((idx, alpha, r2_slope, resid, F0_dev))
        else:
            node = key
            out.append((node, r2_slope, resid, F0_dev))
    return out

planck_res = residuals_from_groups(planck, is_planck=True)
uv_res = residuals_from_groups(uv, is_planck=False)

with open("zmg_cl_ir150_residuals_planck.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["idx","alpha","r2_slope","resid=r2_slope-1.5","F0_dev"])
    for row in planck_res:
        w.writerow(row)

with open("zmg_cl_ir150_residuals_uv54.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["node","r2_slope","resid=r2_slope-1.5","F0_dev"])
    for row in uv_res:
        w.writerow(row)

print("Saved: ir150_V_vs_q2_fit.png, ir150_F_vs_q2_IR_model.png, zmg_cl_ir150_residuals_planck.csv, zmg_cl_ir150_residuals_uv54.csv")
