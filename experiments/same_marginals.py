"""A dataset that a fixed marginal release cannot tell apart from NLTCS (Theorem 1).

For a fixed workload (the spanning tree of two-way marginals that MST selected in run 0
of the coverage study) and an unmeasured target, solve the identification LP for its
upper end on the junction tree, and assemble an integer dataset whose clique tables are
the optimal solution. The result has exactly the measured marginals of NLTCS, so every
mechanism that releases only those marginals has the same output distribution on both
datasets, but its target count is U instead of the true count. On tree releases the LP
optimum is integral (checked here), so the dataset exists.

The model mode adds a third dataset, drawn uniformly from the datasets of n records with
these measured marginals. That is the law of a sample from any model on the tree given its
sufficient statistics, so NAPSU-MQ's maximum-entropy model is correct for it.

experiments/napsu_mq.py then runs NAPSU-MQ with these fixed queries on each dataset, and
the certify mode computes the FISSION-3 certificate on releases of the same tables, with
MST's two-way noise scale at the same epsilon, for each dataset.

Usage: PYTHONPATH=src python experiments/same_marginals.py OUT_DIR [TARGET_INDEX]
       PYTHONPATH=src python experiments/same_marginals.py model OUT_DIR
       PYTHONPATH=src python experiments/same_marginals.py certify OUT_DIR RELEASES
Writes OUT_DIR/records.csv (the new dataset) and OUT_DIR/workload.json (queries, target);
model writes OUT_DIR/records_model.csv and adds its target count to workload.json;
certify writes OUT_DIR/certificates.csv.
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from private_structural_identification import datasets
from private_structural_identification.certificates import (
    certify,
    fission,
    project_to_cone,
    shortest_optimal_direction,
)
from private_structural_identification.junction_tree import CountLP, solve_lp
from private_structural_identification.releases import cdp_rho, run_mst

EPSILON, DELTA, TAU, ALPHA = 1.0, 1e-9, 3.0, 0.05


def records_from_tables(model: CountLP, tables: np.ndarray) -> np.ndarray:
    """Integer records whose clique tables equal the given consistent integer tables:
    the root's records are listed cell by cell, and each child clique assigns its free
    variables within every separator cell (the separator counts agree)."""
    cards = model.cardinalities
    counts = np.rint(tables).astype(np.int64)
    root = model.order[0]
    shape = tuple(cards[v] for v in model.cliques[root])
    cells = np.repeat(np.arange(int(np.prod(shape))), counts[model.offsets[root]:model.offsets[root + 1]])
    records = np.full((cells.size, len(cards)), -1, dtype=np.int64)
    records[:, list(model.cliques[root])] = np.stack(np.unravel_index(cells, shape), axis=1)
    for child in model.order[1:]:
        clique, sep = model.cliques[child], model.separator(child)
        free = [v for v in clique if v not in sep]
        table = counts[model.offsets[child]:model.offsets[child + 1]].reshape(tuple(cards[v] for v in clique))
        table = table.transpose([clique.index(v) for v in (*sep, *free)])
        table = table.reshape(int(np.prod([cards[v] for v in sep])), -1)
        key = np.ravel_multi_index(tuple(records[:, v] for v in sep), tuple(cards[v] for v in sep))
        order = np.argsort(key, kind="stable")
        if not np.array_equal(np.bincount(key, minlength=table.shape[0]), table.sum(axis=1)):
            raise ValueError("Clique tables are not consistent on a separator.")
        assigned = np.concatenate([np.repeat(np.arange(table.shape[1]), row) for row in table])
        values = np.unravel_index(assigned, tuple(cards[v] for v in free))
        for v, column in zip(free, values):
            records[order, v] = column
    return records


def draw_with_tree_marginals(records: np.ndarray, edges: list[tuple[int, int]],
                             rng: np.random.Generator) -> np.ndarray:
    """A uniform draw from the datasets (sequences of records) whose marginals on the edges
    of a spanning tree equal those of ``records``: from a root, each attribute's values are
    those it takes next to each value of its tree neighbour, in random order."""
    new = np.full_like(records, -1)
    new[:, 0] = rng.permutation(records[:, 0])
    done, left = {0}, list(edges)
    while left:
        parent, child, edge = next((a, b, e) for e in left for a, b in (e, e[::-1]) if a in done and b not in done)
        for value in np.unique(records[:, parent]):
            new[new[:, parent] == value, child] = rng.permutation(records[records[:, parent] == value, child])
        done.add(child)
        left.remove(edge)
    if (new < 0).any():
        raise ValueError("The edges do not span the attributes.")
    return new


def model_dataset(out: Path) -> None:
    work = json.loads((out / "workload.json").read_text())
    data = datasets.load("nltcs")
    edges = [tuple(e) for e in work["queries"]]
    new = draw_with_tree_marginals(data.records, edges, np.random.default_rng(zlib.crc32(b"same-marginals-model")))
    model = datasets.Dataset("nltcs-model", data.cardinalities, new)
    for edge in edges:
        for cell in np.ndindex(*(data.cardinalities[v] for v in edge)):
            assert model.count(edge, cell) == data.count(edge, cell), "measured marginals differ"
    work["truth_model"] = model.count(tuple(work["scope"]), tuple(work["cell"]))
    np.savetxt(out / "records_model.csv", new, fmt="%d", delimiter=",")
    (out / "workload.json").write_text(json.dumps(work, indent=1))
    print(f"target {work['scope']}: {work['truth_model']} in the dataset drawn from the tree model")


def certify_releases(out: Path, releases: int) -> None:
    """FISSION-3 certificates for the workload's target on fresh Gaussian releases of the
    measured two-way tables of NLTCS and of the constructed dataset."""
    import pandas as pd
    work = json.loads((out / "workload.json").read_text())
    data = datasets.load("nltcs")
    edges = [tuple(e) for e in work["queries"]]
    scope = tuple(work["scope"])
    table = np.zeros(tuple(data.cardinalities[v] for v in scope))
    table[tuple(work["cell"])] = 1.0
    model = CountLP(data.cardinalities, edges, scope, table)
    d = len(data.cardinalities)
    sigma = float(np.sqrt(3 / (2 * cdp_rho(EPSILON, DELTA)))) * np.sqrt(d - 1)  # MST's two-way scale
    sources = {"nltcs": data.records,
               "upper": np.loadtxt(out / "records.csv", dtype=np.int64, delimiter=","),
               "model": np.loadtxt(out / "records_model.csv", dtype=np.int64, delimiter=",")}
    truths = {"nltcs": work["truth_nltcs"], "upper": work["truth_new"], "model": work["truth_model"]}
    rows = []
    for name, records in sources.items():
        b = model.A @ model.clique_counts(records)
        for seed in range(releases):
            rng = np.random.default_rng(zlib.crc32(f"same-marginals-{name}-{seed}".encode()))
            y = b + rng.normal(0.0, sigma, b.shape)
            f, g, _, sd_g = fission(y, sigma, TAU, rng)
            low, high = certify(shortest_optimal_direction(model, project_to_cone(model, f)), g, sd_g, ALPHA)
            rows.append({"dataset": name, "seed": seed, "low": low, "high": high,
                         "truth": truths[name]})
            print(f"{name} {seed}: [{low:.0f}, {high:.0f}]", flush=True)
    pd.DataFrame(rows).to_csv(out / "certificates.csv", index=False)


def main():
    if sys.argv[1] == "certify":
        certify_releases(Path(sys.argv[2]), int(sys.argv[3]))
        return
    if sys.argv[1] == "model":
        model_dataset(Path(sys.argv[2]))
        return
    out, index = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 6
    data = datasets.load("nltcs")
    rng = np.random.default_rng(zlib.crc32(b"mst-coverage-nltcs-1.0-0"))
    edges = [tuple(int(v) for v in e) for e in run_mst(data.records, data.cardinalities, 1.0, 1e-9, rng).edges]
    scope, cell = datasets.targets(data)[index]
    if any(set(scope) <= set(e) for e in edges):
        raise SystemExit(f"Target {scope} is measured by the tree.")
    table = np.zeros(tuple(data.cardinalities[v] for v in scope))
    table[tuple(cell)] = 1.0
    model = CountLP(data.cardinalities, edges, scope, table)
    b = model.A @ model.clique_counts(data.records)
    result = solve_lp(-model.c, A_eq=sp.vstack([model.A, model.M], format="csr"),
                      b_eq=np.r_[b, np.zeros(model.M.shape[0])], bounds=(0, None))
    if not result.success or np.abs(result.x - np.rint(result.x)).max() > 1e-6:
        raise SystemExit("The LP optimum is not integral; no integer dataset is constructed.")
    records = records_from_tables(model, result.x)
    new = datasets.Dataset("nltcs-upper", data.cardinalities, records)
    assert np.array_equal(model.A @ model.clique_counts(records), b), "measured marginals differ"
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out / "records.csv", records, fmt="%d", delimiter=",")
    (out / "workload.json").write_text(json.dumps(
        {"queries": edges, "target_index": index, "scope": scope, "cell": cell,
         "truth_nltcs": data.count(scope, cell), "truth_new": new.count(scope, cell),
         "identified": [float(v) for v in model.identified_interval(b)], "n": int(records.shape[0])}, indent=1))
    print(f"target {scope} cell {cell}: NLTCS {data.count(scope, cell)}, new dataset {new.count(scope, cell)}; "
          f"{len(edges)} measured marginals identical; n = {records.shape[0]}")


if __name__ == "__main__":
    main()
