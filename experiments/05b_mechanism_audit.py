"""
Milestone REFERENCE GAP AUDIT Mechanism Audit Script:
Diagnoses the Reference-Prior Gap (G_REF) and decomposes TA vs BOX certificate widths.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from private_structural_identification.real_data import (
    load_adult_benchmark,
    load_bank_benchmark,
    load_credit_benchmark,
)
from private_structural_identification.workloads import marginal_operator
from private_structural_identification.target_aware import find_canonical_dual_directions


def run_mechanism_audit():
    benchmarks = [
        load_adult_benchmark(),
        load_bank_benchmark(),
        load_credit_benchmark(),
    ]

    rows = []

    for b in benchmarks:
        print(f"Auditing dataset: {b.name} (|D|={b.domain.num_states}, k={b.A_workload.shape[0]})...")
        A = b.A_workload
        P_pop = b.P_pop
        b_pop = A @ P_pop
        d = b.domain.num_states
        k = A.shape[0]

        # 1. Product reference distribution from 1-way marginals
        marginals = []
        for var_idx in range(len(b.domain.cardinalities)):
            op_1way = marginal_operator(b.domain, [(var_idx,)])
            p_var = op_1way @ P_pop
            marginals.append(p_var)
        
        p_prod = marginals[0]
        for p_m in marginals[1:]:
            p_prod = np.kron(p_prod, p_m)

        p_unif = np.full(d, 1.0 / float(d))
        p_oracle = P_pop

        ref_dict = {
            'uniform': p_unif,
            'product': p_prod,
            'oracle': p_oracle,
        }

        # Matrix for affine span check: [A^T, 1]
        M = np.column_stack([A.T, np.ones(d)])

        for t_name in b.target_names:
            c = b.target_vectors[t_name]
            s_true = b.true_target_values[t_name]
            a_id = b.exact_id_ambiguity[t_name]
            id_status = 'ALREADY_IDENTIFIED' if a_id <= 1e-10 else 'PARTIALLY_IDENTIFIED'

            # 1. Minimum residual in affine span
            sol, residuals, rank, s = np.linalg.lstsq(M, c, rcond=None)
            recon = M @ sol
            r_span = float(np.max(np.abs(recon - c)))

            # 2. Population-optimal dual (solved directly at b_pop)
            c_dual_up = np.concatenate([b_pop, [1.0]])
            res_pop_up = linprog(c=c_dual_up, A_ub=-M, b_ub=-c, bounds=[(None, None)]*(k+1), method='highs')
            lam_pop_up = res_pop_up.x[:k]
            nu_pop_up = res_pop_up.x[k]
            u_pop = res_pop_up.fun

            res_pop_low = linprog(c=-c_dual_up, A_ub=M, b_ub=c, bounds=[(None, None)]*(k+1), method='highs')
            lam_pop_low = res_pop_low.x[:k]
            eta_pop_low = res_pop_low.x[k]
            l_pop = -res_pop_low.fun

            # 3. Evaluate candidate reference distributions
            ref_metrics = {}
            for r_name, p_r in ref_dict.items():
                dual_p = find_canonical_dual_directions(A=A, c=c, domain=b.domain, p_ref=p_r)
                u_ref = float(np.dot(dual_p.lambda_upper, b_pop) + dual_p.nu_upper)
                l_ref = float(np.dot(dual_p.mu_lower, b_pop) + dual_p.eta_lower)
                # Mathematical bounds clipping
                u_ref_clip = min(float(np.max(c)), u_ref)
                l_ref_clip = max(float(np.min(c)), l_ref)
                a_ref = max(0.0, u_ref_clip - l_ref_clip)
                g_ref = a_ref - a_id

                ref_metrics[r_name] = {
                    'a_ref': a_ref,
                    'g_ref': g_ref,
                    'u_ref': u_ref,
                    'l_ref': l_ref,
                    'lambda_up': dual_p.lambda_upper,
                    'lambda_low': dual_p.mu_lower,
                }

            # Compare frozen uniform dual with pop-optimal dual
            lam_0_up = ref_metrics['uniform']['lambda_up']
            lam_0_low = ref_metrics['uniform']['lambda_low']
            diff_up_l1 = float(np.sum(np.abs(lam_0_up - lam_pop_up)))
            diff_up_l2 = float(np.linalg.norm(lam_0_up - lam_pop_up))
            diff_low_l1 = float(np.sum(np.abs(lam_0_low - lam_pop_low)))
            diff_low_l2 = float(np.linalg.norm(lam_0_low - lam_pop_low))

            rows.append({
                'dataset': b.name,
                'target': t_name,
                'status': id_status,
                'true_value': s_true,
                'r_span': r_span,
                'A_ID': a_id,
                'A_REF_uniform': ref_metrics['uniform']['a_ref'],
                'G_REF_uniform': ref_metrics['uniform']['g_ref'],
                'A_REF_product_diagnostic': ref_metrics['product']['a_ref'],
                'G_REF_product_diagnostic': ref_metrics['product']['g_ref'],
                'A_REF_oracle_diagnostic': ref_metrics['oracle']['a_ref'],
                'G_REF_oracle_diagnostic': ref_metrics['oracle']['g_ref'],
                'diff_up_l1_to_pop': diff_up_l1,
                'diff_up_l2_to_pop': diff_up_l2,
                'diff_low_l1_to_pop': diff_low_l1,
                'diff_low_l2_to_pop': diff_low_l2,
            })

    df_out = pd.DataFrame(rows)
    df_out.to_csv('results/real_data_benchmark/reference_gap_audit.csv', index=False)
    print("\n=== REFERENCE GAP AUDIT REFERENCE GAP AUDIT RESULTS ===")
    print(df_out[['dataset', 'target', 'status', 'r_span', 'A_ID', 'A_REF_uniform', 'G_REF_uniform', 'G_REF_product_diagnostic', 'G_REF_oracle_diagnostic']].to_string())
    print("\nSaved results/real_data_benchmark/reference_gap_audit.csv successfully.")


if __name__ == "__main__":
    run_mechanism_audit()
