# postproc_ir150_snr_scan.py
# Requires: numpy, matplotlib (optional)
import csv
import math
import numpy as np

PLANCK_FILE = "zmg_cl_ir150_planck_V_series.csv"  # idx,alpha,q,V
UV54_FILE = "zmg_cl_ir150_uv54_V_series.csv"      # node,q,V
R2_TARGET = 1.5
Q2_MAX_FOR_FIT = 0.02  # narrow IR window to minimize O(q^4) leakage
ERR_THRESH = 0.01      # 1% relative error target on <r^2>

def read_planck(path):
    rows = []
    with open(path, "r", newline="") as f:
        r = csv.reader(f); next(r)
        for row in r:
            idx, alpha, q, V = row
            rows.append((int(float(idx)), float(alpha), float(q), float(V)))
    return rows

def group_planck(rows):
    groups = {}
    for idx, alpha, q, V in rows:
        key = (idx, alpha)
        groups.setdefault(key, {"q": [], "V": []})
        groups[key]["q"].append(q); groups[key]["V"].append(V)
    for k in groups:
        groups[k]["q"] = np.array(groups[k]["q"], dtype=np.float64)
        groups[k]["V"] = np.array(groups[k]["V"], dtype=np.float64)
    return groups

def linear_fit_q2(y, q, q2_max):
    q2 = q**2
    m = q2 <= q2_max
    X = np.stack([np.ones_like(q2[m]), q2[m]], axis=1)
    y_m = y[m]
    beta, *_ = np.linalg.lstsq(X, y_m, rcond=None)  # [a0, c1]
    return beta, m

def simulate_noise_and_fit(q, V_clean, sigma, q2_max):
    Vn = V_clean + np.random.normal(0.0, sigma, size=V_clean.shape)
    (a0, c1), mask = linear_fit_q2(Vn, q, q2_max)
    r2_est = -6.0 * c1
    return r2_est, a0, c1

def required_sigma_for_err(q, V_clean, q2_max, r2_target, rel_err=0.01, trials=200, bracket=(1e-5, 1e-1)):
    lo, hi = bracket
    # Coarse check: ensure bracketing
    def mean_rel_err_at(sg):
        ests = []
        for _ in range(trials):
            r2_est, *_ = simulate_noise_and_fit(q, V_clean, sg, q2_max)
            ests.append(r2_est)
        ests = np.array(ests)
        mu = ests.mean()
        return abs(mu - r2_target) / (r2_target + 1e-30)
    e_lo = mean_rel_err_at(lo)
    e_hi = mean_rel_err_at(hi)
    # Expand if needed
    expand = 0
    while e_lo < rel_err and lo > 1e-8 and expand < 6:
        hi, e_hi = lo, e_lo
        lo *= 0.1
        e_lo = mean_rel_err_at(lo); expand += 1
    expand = 0
    while e_hi > rel_err and hi < 1.0 and expand < 6:
        lo, e_lo = hi, e_hi
        hi *= 10.0
        e_hi = mean_rel_err_at(hi); expand += 1
    # Bisection on sigma
    for _ in range(18):
        mid = math.sqrt(lo * hi)
        e_mid = mean_rel_err_at(mid)
        if e_mid > rel_err: lo, e_lo = mid, e_mid
        else: hi, e_hi = mid, e_mid
    return hi  # minimal sigma meeting rel_err on average

def main():
    # Load Planck-line series
    planck_rows = read_planck(PLANCK_FILE)
    planck = group_planck(planck_rows)

    # Choose a few representative alphas across trajectory
    keys = sorted(planck.keys(), key=lambda k: (k[0], k[1]))
    sample_keys = [keys[0], keys[len(keys)//2], keys[-1]]

    out_rows = []
    for key in sample_keys:
        q = planck[key]["q"]; V = planck[key]["V"]
        base_beta, mask = linear_fit_q2(V, q, Q2_MAX_FOR_FIT)
        r2_base = -6.0 * base_beta[1]
        # Monte Carlo to find required sigma for 1% relative error
        sigma_req = required_sigma_for_err(q, V, Q2_MAX_FOR_FIT, R2_TARGET, rel_err=ERR_THRESH, trials=200)
        snr_req = 1.0 / sigma_req
        out_rows.append((key[0], key[1], float(r2_base), float(sigma_req), float(snr_req)))

    with open("zmg_cl_ir150_snr_planck.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx","alpha","r2_clean_fit","sigma_required","SNR_required"])
        for row in out_rows:
            w.writerow(row)

    print("Saved: zmg_cl_ir150_snr_planck.csv")

if __name__ == "__main__":
    np.random.seed(42)
    main()
