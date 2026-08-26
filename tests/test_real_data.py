from __future__ import annotations

import numpy as np
import pytest

from private_structural_identification.real_data import (
    load_adult_benchmark,
    load_bank_benchmark,
    load_credit_benchmark,
)
from private_structural_identification.laplace import LaplacePrivacyAccounting
from private_structural_identification.sampling import (
    JointSamplingPrivacyBudget,
    sample_empirical_distribution,
)
from private_structural_identification.target_aware import (
    find_canonical_dual_directions,
    target_aware_structural_certificate,
)


def test_adult_benchmark_deterministic_properties():
    b = load_adult_benchmark()
    assert b.name == "adult"
    assert b.domain.num_states == 216
    assert len(b.df_preprocessed) == 32561
    assert b.A_workload.shape == (56, 216)
    assert b.num_scopes == 10
    assert "Adult-T1" in b.target_names
    assert "Adult-T2" in b.target_names
    # Adult-T1 is 2-way => point-identified
    assert b.exact_id_ambiguity["Adult-T1"] == pytest.approx(0.0, abs=1e-10)
    # Adult-T2 is 3-way => partially-identified
    assert b.exact_id_ambiguity["Adult-T2"] > 0.01


def test_bank_benchmark_deterministic_properties():
    b = load_bank_benchmark()
    assert b.name == "bank"
    assert b.domain.num_states == 108
    assert len(b.df_preprocessed) == 45211
    assert b.A_workload.shape == (46, 108)
    assert b.num_scopes == 10
    assert "Bank-T1" in b.target_names
    assert "Bank-T2" in b.target_names
    assert b.exact_id_ambiguity["Bank-T1"] == pytest.approx(0.0, abs=1e-10)
    assert b.exact_id_ambiguity["Bank-T2"] > 0.01


def test_credit_benchmark_deterministic_properties():
    b = load_credit_benchmark()
    assert b.name == "credit"
    assert b.domain.num_states == 162
    assert len(b.df_preprocessed) == 30000
    assert b.A_workload.shape == (50, 162)
    assert b.num_scopes == 10
    assert "Credit-T1" in b.target_names
    assert "Credit-T2" in b.target_names
    assert b.exact_id_ambiguity["Credit-T1"] == pytest.approx(0.0, abs=1e-10)
    assert b.exact_id_ambiguity["Credit-T2"] > 0.01


def test_target_aware_real_data_coverage_implication():
    """Verify on real-data benchmark that target-aware certificate contains true structural value."""
    b = load_adult_benchmark()
    c = b.target_vectors["Adult-T1"]
    true_s = b.true_target_values["Adult-T1"]

    acc = LaplacePrivacyAccounting(
        epsilon=1.0,
        sample_size=1000,
        num_scopes=b.num_scopes,
        neighbor_definition="replacement",
    )

    rng = np.random.default_rng(12345)
    cert = target_aware_structural_certificate(
        A=b.A_workload,
        P=b.P_pop,
        c=c,
        sample_size=1000,
        privacy_accounting=acc,
        domain=b.domain,
        rng=rng,
    )

    assert cert.is_covered
    assert cert.lower <= true_s <= cert.upper
    assert 0.0 <= cert.lower <= cert.upper <= 1.0


def test_no_runtime_import_of_paper_ii():
    """Verify that private-structural-identification does not import or require adversarial-witness."""
    import sys
    assert "structural_diameter" not in sys.modules
    assert "adversarial_witness" not in sys.modules
