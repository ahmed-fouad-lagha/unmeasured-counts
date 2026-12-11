"""Benchmarks at the scale of the marginal-release literature.

Datasets are the discretized tables of McKenna et al. (AIM, VLDB 2022), from
github.com/ryan112358/hd-datasets (``scripts/download_hd_datasets.sh``). Each
dataset is treated as the population P; certification samples are drawn from it.

Workloads and targets are functions of the population and fixed seeds only. The
population is a fixed parameter, so they are independent of the certification
sample and noise, which is all the coverage guarantee needs.

Workloads
    ``mst``: every one-way marginal plus the maximum spanning tree of two-way
    marginals under population mutual information (the structure MST releases).
    ``mst+3``: the same plus three further two-way marginals drawn with a seed,
    which closes cycles; the junction tree then needs fill edges.

Targets
    ``released-2way``: a released two-way cell (point identified);
    ``unreleased-2way``: a cell of an unreleased pair of variables;
    ``unreleased-3way``: a cell of a variable triple not inside any released scope.
    Cells are the values of a record drawn uniformly from the population, so a
    target's population mass is typically non-negligible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from private_structural_identification.seeding import stable_seed

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "hd-datasets"
DATASETS = ("adult", "salary", "msnbc", "fire", "nltcs", "titanic")
TARGET_KINDS = ("released-2way", "unreleased-2way", "unreleased-3way")


@dataclass(frozen=True)
class Population:
    name: str
    variables: tuple[str, ...]
    cardinalities: tuple[int, ...]
    records: np.ndarray  # (N, d) integer codes

    @property
    def size(self) -> int:
        return int(self.records.shape[0])

    def marginal(self, scope: tuple[int, ...]) -> np.ndarray:
        """Population marginal on ``scope`` (C order over the scope's own order)."""
        shape = tuple(self.cardinalities[v] for v in scope)
        index = np.ravel_multi_index(tuple(self.records[:, v] for v in scope), shape)
        return np.bincount(index, minlength=int(np.prod(shape))) / self.size


def load_population(name: str, data_dir: Path = DATA_DIR) -> Population:
    domain = json.loads((data_dir / f"{name}-domain.json").read_text())
    frame = pd.read_csv(data_dir / f"{name}.csv")
    variables = tuple(domain)
    records = frame[list(variables)].to_numpy(dtype=np.int64)
    cards = tuple(int(domain[v]) for v in variables)
    if records.min() < 0 or np.any(records.max(axis=0) >= np.array(cards)):
        raise ValueError(f"{name}: codes fall outside the domain file.")
    return Population(name, variables, cards, records)


def mutual_information(population: Population, a: int, b: int) -> float:
    joint = population.marginal((a, b)).reshape(population.cardinalities[a],
                                                population.cardinalities[b])
    outer = joint.sum(1, keepdims=True) * joint.sum(0, keepdims=True)
    mask = joint > 0
    return float(np.sum(joint[mask] * np.log(joint[mask] / outer[mask])))


def mst_pairs(population: Population) -> list[tuple[int, int]]:
    """Maximum spanning tree of variable pairs under population mutual information."""
    d = len(population.cardinalities)
    weights = sorted(((mutual_information(population, a, b), a, b)
                      for a, b in combinations(range(d), 2)), key=lambda t: (-t[0], t[1], t[2]))
    parent = list(range(d))

    def find(v: int) -> int:
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    tree = []
    for _, a, b in weights:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            tree.append((a, b))
    return sorted(tree)


def workload_scopes(population: Population, workload: str) -> list[tuple[int, ...]]:
    d = len(population.cardinalities)
    pairs = mst_pairs(population)
    if workload == "mst+3":
        rng = np.random.default_rng(stable_seed("benchmark-workload-v1", population.name))
        others = [p for p in combinations(range(d), 2) if p not in pairs]
        extra = rng.choice(len(others), size=min(3, len(others)), replace=False)
        pairs = sorted(pairs + [others[i] for i in extra])
    elif workload != "mst":
        raise ValueError(f"Unknown workload {workload!r}.")
    return [(v,) for v in range(d)] + [tuple(p) for p in pairs]


@dataclass(frozen=True)
class Target:
    kind: str
    scope: tuple[int, ...]
    cell: tuple[int, ...]

    def table(self, cardinalities: tuple[int, ...]) -> np.ndarray:
        table = np.zeros(tuple(cardinalities[v] for v in self.scope))
        table[self.cell] = 1.0
        return table

    @property
    def label(self) -> str:
        return f"{self.kind}:" + ",".join(f"{v}={x}" for v, x in zip(self.scope, self.cell))


def draw_targets(population: Population, scopes: list[tuple[int, ...]], kind: str,
                 count: int, workload: str) -> list[Target]:
    """``count`` distinct targets of one kind, from a seed fixed by dataset, workload and kind."""
    rng = np.random.default_rng(stable_seed("benchmark-targets-v1", population.name, workload,
                                            kind))
    d = len(population.cardinalities)
    released = [s for s in scopes if len(s) == 2]
    covered = [set(s) for s in scopes]
    if kind == "released-2way":
        pool = released
    elif kind == "unreleased-2way":
        pool = [p for p in combinations(range(d), 2) if not any(set(p) <= c for c in covered)]
    elif kind == "unreleased-3way":
        pool = [t for t in combinations(range(d), 3) if not any(set(t) <= c for c in covered)]
    else:
        raise ValueError(f"Unknown target kind {kind!r}.")
    targets: list[Target] = []
    seen: set[tuple] = set()
    attempts = 0
    while len(targets) < count and attempts < 100 * count:
        attempts += 1
        scope = tuple(pool[rng.integers(len(pool))])
        record = population.records[rng.integers(population.size)]
        cell = tuple(int(record[v]) for v in scope)
        if (scope, cell) not in seen:
            seen.add((scope, cell))
            targets.append(Target(kind, scope, cell))
    return targets
