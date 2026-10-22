"""Real tabular dataset preprocessing and benchmark population constructors for Milestone M5.

Datasets Supported:
1. Adult Income (UCI / Census)
2. Bank Marketing (UCI / Portuguese Bank)
3. Taiwanese Credit Default (UCI / Taiwan Credit)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from private_structural_identification.domains import Domain
from private_structural_identification.workloads import marginal_operator, evaluate_workload
from private_structural_identification.bounds import (
    IntervalWorkload,
    interval_structural_bounds,
)


@dataclass(frozen=True)
class RealDatasetBenchmark:
    """Preprocessed benchmark real-data population and structural targets.

    Attributes
    ----------
    name:
        Dataset identifier ('adult', 'bank', 'credit').
    domain:
        Discrete product Domain.
    df_preprocessed:
        Preprocessed DataFrame.
    P_pop:
        Exact empirical population frequency vector of shape (|D|,).
    A_workload:
        Measurement operator matrix of shape (k, |D|).
    scopes:
        List of marginal scopes included in the workload.
    num_scopes:
        Number of scopes M.
    target_names:
        List of structural target names.
    target_vectors:
        Dict mapping target_name -> functional coefficient vector c in R^{|D|}.
    true_target_values:
        Dict mapping target_name -> exact true structural value S(P_pop).
    exact_id_ambiguity:
        Dict mapping target_name -> exact identification width A_ID.
    """

    name: str
    domain: Domain
    df_preprocessed: pd.DataFrame
    P_pop: np.ndarray
    A_workload: np.ndarray
    scopes: list[tuple[int, ...]]
    num_scopes: int
    target_names: list[str]
    target_vectors: dict[str, np.ndarray]
    true_target_values: dict[str, float]
    exact_id_ambiguity: dict[str, float]


def load_adult_benchmark(data_path: Path | str | None = None) -> RealDatasetBenchmark:
    """Load and preprocess Adult Income dataset into a discrete 5-variable benchmark."""
    if data_path is None:
        data_path = Path(__file__).resolve().parent.parent.parent / "data" / "raw" / "adult" / "adult.data"
    else:
        data_path = Path(data_path)

    cols = [
        "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
        "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
        "hours_per_week", "native_country", "income",
    ]
    df_raw = pd.read_csv(data_path, names=cols, sep=r",\s*", engine="python")

    edu_map = {
        "Preschool": "LessThanHS", "1st-4th": "LessThanHS", "5th-6th": "LessThanHS", "7th-8th": "LessThanHS",
        "9th": "LessThanHS", "10th": "LessThanHS", "11th": "LessThanHS", "12th": "LessThanHS",
        "HS-grad": "HSgrad",
        "Some-college": "SomeCollege", "Assoc-voc": "SomeCollege", "Assoc-acdm": "SomeCollege",
        "Bachelors": "BachelorsPlus", "Masters": "BachelorsPlus", "Prof-school": "BachelorsPlus", "Doctorate": "BachelorsPlus",
    }
    marital_map = {
        "Married-civ-spouse": "Married", "Married-spouse-absent": "Married", "Married-AF-spouse": "Married",
        "Never-married": "NeverMarried",
        "Divorced": "SeparatedDivorced", "Separated": "SeparatedDivorced", "Widowed": "SeparatedDivorced",
    }
    occ_map = {
        "Exec-managerial": "WhiteCollar", "Prof-specialty": "WhiteCollar", "Tech-support": "WhiteCollar", "Sales": "WhiteCollar",
        "Craft-repair": "BlueCollar", "Machine-op-inspct": "BlueCollar", "Transport-moving": "BlueCollar", "Handlers-cleaners": "BlueCollar", "Farming-fishing": "BlueCollar",
        "Adm-clerical": "ServiceOther", "Other-service": "ServiceOther", "Priv-house-serv": "ServiceOther", "Protective-serv": "ServiceOther", "Armed-Forces": "ServiceOther", "?": "ServiceOther",
    }

    df = pd.DataFrame()
    df["education"] = df_raw["education"].map(lambda x: edu_map.get(x, "SomeCollege"))
    df["marital_status"] = df_raw["marital_status"].map(lambda x: marital_map.get(x, "SeparatedDivorced"))
    df["occupation"] = df_raw["occupation"].map(lambda x: occ_map.get(x, "ServiceOther"))
    df["hours_per_week"] = pd.cut(df_raw["hours_per_week"], bins=[-1, 39, 40, 100], labels=["PartTime", "FullTime", "OverTime"])
    df["income"] = df_raw["income"].map(lambda x: ">50K" if ">50K" in str(x) else "<=50K")

    # Domain specification: 4 x 3 x 3 x 3 x 2 = 216 states
    edu_cats = ["LessThanHS", "HSgrad", "SomeCollege", "BachelorsPlus"]
    mar_cats = ["Married", "NeverMarried", "SeparatedDivorced"]
    occ_cats = ["WhiteCollar", "BlueCollar", "ServiceOther"]
    hrs_cats = ["PartTime", "FullTime", "OverTime"]
    inc_cats = ["<=50K", ">50K"]

    domain = Domain(
        cardinalities=[len(edu_cats), len(mar_cats), len(occ_cats), len(hrs_cats), len(inc_cats)],
        variable_names=["education", "marital_status", "occupation", "hours_per_week", "income"],
    )

    # Compute empirical population distribution P_pop over domain states
    state_to_idx = {tuple(s): idx for idx, s in enumerate(domain.states)}
    counts = np.zeros(domain.num_states, dtype=np.float64)

    cat_to_int = [
        {c: i for i, c in enumerate(edu_cats)},
        {c: i for i, c in enumerate(mar_cats)},
        {c: i for i, c in enumerate(occ_cats)},
        {c: i for i, c in enumerate(hrs_cats)},
        {c: i for i, c in enumerate(inc_cats)},
    ]

    for row in df.itertuples(index=False):
        tup = tuple(cat_to_int[i][getattr(row, col)] for i, col in enumerate(domain.variable_names))
        counts[state_to_idx[tup]] += 1.0

    P_pop = counts / float(len(df))

    # Workload scopes: All 5 1-way marginals + 5 selected 2-way marginals (10 scopes)
    scopes = [(0,), (1,), (2,), (3,), (4,), (0, 4), (1, 4), (2, 4), (0, 1), (2, 3)]
    A_workload = marginal_operator(domain, scopes)

    # 2 Structural Targets:
    # Adult-T1: P(income == '>50K' and marital_status == 'Married') [2-way, Point-Identified]
    c_t1 = np.zeros(domain.num_states, dtype=np.float64)
    # Adult-T2: P(income == '>50K' and occupation == 'WhiteCollar' and hours_per_week == 'OverTime') [3-way, Partially-Identified]
    c_t2 = np.zeros(domain.num_states, dtype=np.float64)

    for idx, state in enumerate(domain.states):
        # state: (edu, mar, occ, hrs, inc)
        is_high_income = (state[4] == cat_to_int[4][">50K"])
        is_married = (state[1] == cat_to_int[1]["Married"])
        is_white_collar = (state[2] == cat_to_int[2]["WhiteCollar"])
        is_overtime = (state[3] == cat_to_int[3]["OverTime"])

        if is_high_income and is_married:
            c_t1[idx] = 1.0
        if is_high_income and is_white_collar and is_overtime:
            c_t2[idx] = 1.0

    target_vectors = {"Adult-T1": c_t1, "Adult-T2": c_t2}
    true_values = {k: float(np.dot(c, P_pop)) for k, c in target_vectors.items()}

    # Exact identification ambiguity A_ID under exact workload b_pop = A_workload @ P_pop
    b_pop = A_workload @ P_pop
    w_exact = IntervalWorkload(A=A_workload, lower=b_pop, upper=b_pop, domain=domain)
    exact_ambiguity = {}
    for t_name, c_vec in target_vectors.items():
        res = interval_structural_bounds(w_exact, c_vec)
        exact_ambiguity[t_name] = res.ambiguity

    return RealDatasetBenchmark(
        name="adult",
        domain=domain,
        df_preprocessed=df,
        P_pop=P_pop,
        A_workload=A_workload,
        scopes=scopes,
        num_scopes=len(scopes),
        target_names=["Adult-T1", "Adult-T2"],
        target_vectors=target_vectors,
        true_target_values=true_values,
        exact_id_ambiguity=exact_ambiguity,
    )


def load_bank_benchmark(data_path: Path | str | None = None) -> RealDatasetBenchmark:
    """Load and preprocess Bank Marketing dataset into a discrete 5-variable benchmark."""
    if data_path is None:
        data_path = Path(__file__).resolve().parent.parent.parent / "data" / "raw" / "bank_marketing" / "bank-full.csv"
    else:
        data_path = Path(data_path)

    df_raw = pd.read_csv(data_path, sep=";")

    df = pd.DataFrame()
    df["education"] = df_raw["education"].map(lambda x: x if x in ["primary", "secondary", "tertiary"] else "secondary")
    df["marital"] = df_raw["marital"].map(lambda x: x if x in ["married", "single", "divorced"] else "single")
    df["contact"] = df_raw["contact"].map(lambda x: x if x in ["cellular", "telephone", "unknown"] else "unknown")
    df["housing"] = df_raw["housing"].map(lambda x: x if x in ["yes", "no"] else "no")
    df["y"] = df_raw["y"].map(lambda x: "yes" if x == "yes" else "no")

    # Domain specification: 3 x 3 x 3 x 2 x 2 = 108 states
    edu_cats = ["primary", "secondary", "tertiary"]
    mar_cats = ["married", "single", "divorced"]
    con_cats = ["cellular", "telephone", "unknown"]
    hou_cats = ["yes", "no"]
    y_cats = ["no", "yes"]

    domain = Domain(
        cardinalities=[len(edu_cats), len(mar_cats), len(con_cats), len(hou_cats), len(y_cats)],
        variable_names=["education", "marital", "contact", "housing", "y"],
    )

    state_to_idx = {tuple(s): idx for idx, s in enumerate(domain.states)}
    counts = np.zeros(domain.num_states, dtype=np.float64)

    cat_to_int = [
        {c: i for i, c in enumerate(edu_cats)},
        {c: i for i, c in enumerate(mar_cats)},
        {c: i for i, c in enumerate(con_cats)},
        {c: i for i, c in enumerate(hou_cats)},
        {c: i for i, c in enumerate(y_cats)},
    ]

    for row in df.itertuples(index=False):
        tup = tuple(cat_to_int[i][getattr(row, col)] for i, col in enumerate(domain.variable_names))
        counts[state_to_idx[tup]] += 1.0

    P_pop = counts / float(len(df))

    scopes = [(0,), (1,), (2,), (3,), (4,), (0, 4), (1, 4), (2, 4), (0, 1), (2, 3)]
    A_workload = marginal_operator(domain, scopes)

    # Targets:
    # Bank-T1: P(y == 'yes' and contact == 'cellular') [2-way, Point-Identified]
    c_t1 = np.zeros(domain.num_states, dtype=np.float64)
    # Bank-T2: P(y == 'yes' and education == 'tertiary' and marital == 'married') [3-way, Partially-Identified]
    c_t2 = np.zeros(domain.num_states, dtype=np.float64)

    for idx, state in enumerate(domain.states):
        # state: (edu, mar, con, hou, y)
        is_subscribed = (state[4] == cat_to_int[4]["yes"])
        is_cellular = (state[2] == cat_to_int[2]["cellular"])
        is_tertiary = (state[0] == cat_to_int[0]["tertiary"])
        is_married = (state[1] == cat_to_int[1]["married"])

        if is_subscribed and is_cellular:
            c_t1[idx] = 1.0
        if is_subscribed and is_tertiary and is_married:
            c_t2[idx] = 1.0

    target_vectors = {"Bank-T1": c_t1, "Bank-T2": c_t2}
    true_values = {k: float(np.dot(c, P_pop)) for k, c in target_vectors.items()}

    b_pop = A_workload @ P_pop
    w_exact = IntervalWorkload(A=A_workload, lower=b_pop, upper=b_pop, domain=domain)
    exact_ambiguity = {}
    for t_name, c_vec in target_vectors.items():
        res = interval_structural_bounds(w_exact, c_vec)
        exact_ambiguity[t_name] = res.ambiguity

    return RealDatasetBenchmark(
        name="bank",
        domain=domain,
        df_preprocessed=df,
        P_pop=P_pop,
        A_workload=A_workload,
        scopes=scopes,
        num_scopes=len(scopes),
        target_names=["Bank-T1", "Bank-T2"],
        target_vectors=target_vectors,
        true_target_values=true_values,
        exact_id_ambiguity=exact_ambiguity,
    )


def load_credit_benchmark(data_path: Path | str | None = None) -> RealDatasetBenchmark:
    """Load and preprocess Taiwanese Credit Default dataset into a discrete 5-variable benchmark."""
    if data_path is None:
        data_path = Path(__file__).resolve().parent.parent.parent / "data" / "raw" / "taiwanese_credit" / "default_of_credit_card_clients.xls"
    else:
        data_path = Path(data_path)

    df_raw = pd.read_excel(data_path, header=1, engine="calamine")

    df = pd.DataFrame()
    df["PAY_0"] = df_raw["PAY_0"].map(lambda x: "paid_duly" if x <= 0 else ("delay_1m" if x == 1 else "delay_2m_plus"))
    df["PAY_2"] = df_raw["PAY_2"].map(lambda x: "paid_duly" if x <= 0 else ("delay_1m" if x == 1 else "delay_2m_plus"))
    df["LIMIT_BAL"] = pd.qcut(df_raw["LIMIT_BAL"], q=3, labels=["low", "med", "high"])
    df["EDUCATION"] = df_raw["EDUCATION"].map(lambda x: "grad_school" if x == 1 else ("university" if x == 2 else "other"))
    col_def = "default payment next month" if "default payment next month" in df_raw.columns else df_raw.columns[-1]
    df["default"] = df_raw[col_def].map(lambda x: "default" if x == 1 else "non_default")

    # Domain specification: 3 x 3 x 3 x 3 x 2 = 162 states
    p0_cats = ["paid_duly", "delay_1m", "delay_2m_plus"]
    p2_cats = ["paid_duly", "delay_1m", "delay_2m_plus"]
    lim_cats = ["low", "med", "high"]
    edu_cats = ["grad_school", "university", "other"]
    def_cats = ["non_default", "default"]

    domain = Domain(
        cardinalities=[len(p0_cats), len(p2_cats), len(lim_cats), len(edu_cats), len(def_cats)],
        variable_names=["PAY_0", "PAY_2", "LIMIT_BAL", "EDUCATION", "default"],
    )

    state_to_idx = {tuple(s): idx for idx, s in enumerate(domain.states)}
    counts = np.zeros(domain.num_states, dtype=np.float64)

    cat_to_int = [
        {c: i for i, c in enumerate(p0_cats)},
        {c: i for i, c in enumerate(p2_cats)},
        {c: i for i, c in enumerate(lim_cats)},
        {c: i for i, c in enumerate(edu_cats)},
        {c: i for i, c in enumerate(def_cats)},
    ]

    for row in df.itertuples(index=False):
        tup = tuple(cat_to_int[i][getattr(row, col)] for i, col in enumerate(domain.variable_names))
        counts[state_to_idx[tup]] += 1.0

    P_pop = counts / float(len(df))

    scopes = [(0,), (1,), (2,), (3,), (4,), (0, 4), (1, 4), (2, 4), (0, 1), (2, 3)]
    A_workload = marginal_operator(domain, scopes)

    # Targets:
    # Credit-T1: P(default == 'default' and LIMIT_BAL == 'high') [2-way, Point-Identified]
    c_t1 = np.zeros(domain.num_states, dtype=np.float64)
    # Credit-T2: P(default == 'default' and PAY_0 == 'delay_2m_plus' and PAY_2 == 'delay_2m_plus') [3-way, Partially-Identified]
    c_t2 = np.zeros(domain.num_states, dtype=np.float64)

    for idx, state in enumerate(domain.states):
        # state: (PAY_0, PAY_2, LIMIT_BAL, EDUCATION, default)
        is_default = (state[4] == cat_to_int[4]["default"])
        is_high_limit = (state[2] == cat_to_int[2]["high"])
        is_delay0_2m = (state[0] == cat_to_int[0]["delay_2m_plus"])
        is_delay2_2m = (state[1] == cat_to_int[1]["delay_2m_plus"])

        if is_default and is_high_limit:
            c_t1[idx] = 1.0
        if is_default and is_delay0_2m and is_delay2_2m:
            c_t2[idx] = 1.0

    target_vectors = {"Credit-T1": c_t1, "Credit-T2": c_t2}
    true_values = {k: float(np.dot(c, P_pop)) for k, c in target_vectors.items()}

    b_pop = A_workload @ P_pop
    w_exact = IntervalWorkload(A=A_workload, lower=b_pop, upper=b_pop, domain=domain)
    exact_ambiguity = {}
    for t_name, c_vec in target_vectors.items():
        res = interval_structural_bounds(w_exact, c_vec)
        exact_ambiguity[t_name] = res.ambiguity

    return RealDatasetBenchmark(
        name="credit",
        domain=domain,
        df_preprocessed=df,
        P_pop=P_pop,
        A_workload=A_workload,
        scopes=scopes,
        num_scopes=len(scopes),
        target_names=["Credit-T1", "Credit-T2"],
        target_vectors=target_vectors,
        true_target_values=true_values,
        exact_id_ambiguity=exact_ambiguity,
    )

