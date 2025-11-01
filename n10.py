# smeft_tester.py
# Test SMEFT mapping for ΠΣ+FUV(Λ,p) model using your CSVs:
# - Map Δaℓ -> C_{eγ} -> (C_{eB}, C_{eW}) for (e, μ, τ)
# - Verify reconstruction Δaℓ from C_{eγ} (residuals)
# - Summarize UV-grid and Planck-line behavior
# - Neutrino unit-test: summarize ξ_ν^max from uv_nu_bounds.csv
#
# Inputs: uv_grid_map.csv, planck_line_scan.csv, (optional) uv_nu_bounds.csv
# Outputs: smeft_uv_wilsons_test.csv, smeft_planck_wilsons_test.csv,
#          smeft_uv_summary.csv, smeft_planck_summary.csv, smeft_nu_summary.csv
#
# Note: Set F_match per chosen SMEFT normalization of the dipole operator.

import numpy as np
import pandas as pd
import os

# Electroweak inputs (can be updated from PDG)
sW2 = 0.23122          # sin^2 θ_W
sW  = np.sqrt(sW2)
cW  = np.sqrt(1.0 - sW2)
v   = 246.21965        # GeV

# Lepton masses (GeV)
m_e   = 0.00051099895
m_mu  = 0.1056583755
m_tau = 1.77686

# Matching factor: Δa_ℓ = F_match * v * m_ℓ * Re(C_{eγ})  (placeholder 1.0; set per your convention)
F_match = 1.0

def Ce_gamma_from_delta_a(delta_a, m_lep_GeV, F=F_match):
    # Re(C_{eγ}) = Δa_ℓ / (F v m_ℓ)
    return delta_a / (F * v * m_lep_GeV)

def delta_a_from_Ce_gamma(Ceg, m_lep_GeV, F=F_match):
    return F * v * m_lep_GeV * Ceg

def split_CeB_CeW(Ceg):
    # Minimal-norm split such that C_{eγ} = cW*C_{eB} - sW*C_{eW}
    CeB = Ceg * cW
    CeW = - Ceg * sW
    return CeB, CeW

def process_block(df, key_extra, out_wilsons_csv, out_summary_csv):
    rows = []
    # Compute Wilsons and reconstruction residuals for each row
    for _, r in df.iterrows():
        extras = {}
        if key_extra in r:
            extras[key_extra] = r[key_extra]

        # Extract Δaℓ
        dae  = float(r['dae'])
        damu = float(r['damu'])
        dat  = float(r['dat'])

        # Map to C_{eγ}
        Ceg_e   = Ce_gamma_from_delta_a(dae,  m_e)
        Ceg_mu  = Ce_gamma_from_delta_a(damu, m_mu)
        Ceg_tau = Ce_gamma_from_delta_a(dat,  m_tau)

        # Split to (C_{eB}, C_{eW})
        CeB_e,   CeW_e   = split_CeB_CeW(Ceg_e)
        CeB_mu,  CeW_mu  = split_CeB_CeW(Ceg_mu)
        CeB_tau, CeW_tau = split_CeB_CeW(Ceg_tau)

        # Reconstruct Δaℓ from C_{eγ}
        dae_rec  = delta_a_from_Ce_gamma(Ceg_e,   m_e)
        damu_rec = delta_a_from_Ce_gamma(Ceg_mu,  m_mu)
        dat_rec  = delta_a_from_Ce_gamma(Ceg_tau, m_tau)

        rows.append({
            key_extra: extras.get(key_extra, np.nan),
            'C_eGamma_e': Ceg_e,   'C_eB_e': CeB_e,   'C_eW_e': CeW_e,
            'C_eGamma_mu': Ceg_mu, 'C_eB_mu': CeB_mu, 'C_eW_mu': CeW_mu,
            'C_eGamma_tau': Ceg_tau, 'C_eB_tau': CeB_tau, 'C_eW_tau': CeW_tau,
            'dae_input': dae, 'dae_rec': dae_rec, 'dae_resid': dae_rec - dae,
            'damu_input': damu, 'damu_rec': damu_rec, 'damu_resid': damu_rec - damu,
            'dat_input': dat, 'dat_rec': dat_rec, 'dat_resid': dat_rec - dat
        })
    W = pd.DataFrame(rows)
    W.to_csv(out_wilsons_csv, index=False)

    # Summaries
    def stats(x):
        return pd.Series({'min': np.min(x), 'max': np.max(x), 'mean': np.mean(x), 'std': np.std(x, ddof=0)})

    summary = pd.DataFrame({
        'C_eGamma_e': stats(W['C_eGamma_e']),
        'C_eGamma_mu': stats(W['C_eGamma_mu']),
        'C_eGamma_tau': stats(W['C_eGamma_tau']),
        'dae_resid': stats(W['dae_resid']),
        'damu_resid': stats(W['damu_resid']),
        'dat_resid': stats(W['dat_resid']),
    }).T.reset_index().rename(columns={'index':'quantity'})
    summary.to_csv(out_summary_csv, index=False)
    print(f'[SMEFT-TEST] Wrote {out_wilsons_csv} and {out_summary_csv}')
    return W, summary

def test_uv_grid(uv_csv='uv_grid_map.csv'):
    df = pd.read_csv(uv_csv)  # expects Lambda, p, tau_uv_tail, C_mu, g, dae, damu, dat
    # Build an extra key for traceability
    df['label'] = df.apply(lambda r: f"L={r['Lambda']},p={int(r['p'])}", axis=1)
    return process_block(df, key_extra='label',
                         out_wilsons_csv='smeft_uv_wilsons_test.csv',
                         out_summary_csv='smeft_uv_summary.csv')

def test_planck_line(pl_csv='planck_line_scan.csv'):
    df = pd.read_csv(pl_csv)  # expects ell_over_ellP, Lambda, p, tau_uv_tail, C_mu, g, dae, damu, dat
    return process_block(df, key_extra='ell_over_ellP',
                         out_wilsons_csv='smeft_planck_wilsons_test.csv',
                         out_summary_csv='smeft_planck_summary.csv')

def test_neutrino_unit(uv_nu_csv='uv_nu_bounds.csv'):
    if not os.path.exists(uv_nu_csv):
        print('[NEUTRINO] uv_nu_bounds.csv not found; skipping neutrino test')
        return None, None
    df = pd.read_csv(uv_nu_csv)  # expects xi_nu_max column
    xi = df['xi_nu_max'].values
    summary = pd.DataFrame([{
        'n_points': len(xi),
        'xi_nu_max_min': float(np.min(xi)),
        'xi_nu_max_max': float(np.max(xi)),
        'xi_nu_max_mean': float(np.mean(xi)),
        'xi_nu_max_std': float(np.std(xi, ddof=0))
    }])
    summary.to_csv('smeft_nu_summary.csv', index=False)
    print('[NEUTRINO] Wrote smeft_nu_summary.csv')
    return df, summary

def main():
    # UV-grid test
    test_uv_grid('uv_grid_map.csv')

    # Planck-line test
    test_planck_line('planck_line_scan.csv')

    # Neutrino unit-test (if available)
    test_neutrino_unit('uv_nu_bounds.csv')

if __name__ == '__main__':
    main()
