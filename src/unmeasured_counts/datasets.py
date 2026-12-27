"""Benchmark datasets (discretized, from McKenna et al.'s hd-datasets) and targets."""
from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "hd-datasets"


@dataclass(frozen=True)
class Dataset:
    name: str
    cardinalities: tuple[int, ...]
    records: np.ndarray  # (n, d) integer codes

    @property
    def size(self) -> int:
        return int(self.records.shape[0])

    def count(self, scope: tuple[int, ...], cell: tuple[int, ...]) -> int:
        """Number of records with ``records[:, scope] == cell``."""
        return int(np.all(self.records[:, list(scope)] == np.asarray(cell), axis=1).sum())


def load(name: str, data_dir: Path = DATA_DIR) -> Dataset:
    domain = json.loads((data_dir / f"{name}-domain.json").read_text())
    records = pd.read_csv(data_dir / f"{name}.csv")[list(domain)].to_numpy(dtype=np.int64)
    cards = tuple(int(q) for q in domain.values())
    if records.min() < 0 or np.any(records.max(axis=0) >= np.array(cards)):
        raise ValueError(f"{name}: codes fall outside the domain file.")
    return Dataset(name, cards, records)


def targets(dataset: Dataset, count: int = 50) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """The first ``count`` targets of the dataset, in blocks of five attribute pairs and five
    triples. No two share all their attributes, and each has the cell of a random record (so
    the cell is nonempty). They are drawn once, independently of the releases.

    The first block has the same seed on every dataset, so datasets with equally many attributes
    share its attributes. The later blocks have a seed per dataset."""
    if count % 10:
        raise ValueError("Targets come in blocks of ten.")
    d = len(dataset.cardinalities)
    drawn: dict[tuple[int, ...], tuple[int, ...]] = {}
    for block in range(count // 10):
        rng = np.random.default_rng([zlib.crc32(dataset.name.encode()), block] if block else 0)
        for size in (2, 3):
            goal = len(drawn) + 5
            while len(drawn) < goal:
                scope = tuple(sorted(rng.choice(d, size=size, replace=False).tolist()))
                record = dataset.records[rng.integers(dataset.size)]
                drawn.setdefault(scope, tuple(int(record[v]) for v in scope))
    return list(drawn.items())
