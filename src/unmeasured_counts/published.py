"""A published release: a JSON file with the noisy counts, and questions to it by name.

    {
      "attributes": [{"name": "sex", "values": ["female", "male"]},
                     {"name": "region", "values": ["north", "south", "east"], "merged": ["south", "east"]}],
      "tables": [{"attributes": ["sex", "region"], "counts": [[812, 95], [791, 102]]}],
      "stddev": 12.5,
      "noise": "discrete Gaussian",
      "one_way": {"counts": {"sex": [905, 894], "region": [1603, 97, 88]}, "stddev": 13.1},
      "rho": 0.011,
      "split_seed": 2027
    }

``tables`` are the noisy counts that the certificates use, with noise of standard deviation
``stddev``. ``noise`` is "discrete Gaussian" for whole-number noise, which a real release needs because
the last digits of a floating-point sum can reveal the exact count, or "Gaussian", also if left out.
A table has one axis per attribute, in the order of the attribute's values. Values that the
mechanism merged into one are listed in ``merged``; in the tables they are the last entry of the
axis. (MST also moves a rare value there that it merges with no other.) ``one_way`` is the one-way
log of MST, over the original values, and is left out when the tables were chosen without the data.
``rho`` is the zCDP budget. ``split_seed`` generates the random split of the certificates, so that all
analysts report the same interval. It must be unrelated to the seed of the privacy noise, which has
to stay secret.
"""
from __future__ import annotations

import json
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from unmeasured_counts.interval import count_interval
from unmeasured_counts.releases import Compression, MSTRelease, TreeRelease


@dataclass(frozen=True)
class PublishedRelease:
    """A release with the names of its attributes, the labels of their values and a split seed."""

    release: TreeRelease
    attributes: Mapping[str, tuple[Hashable, ...]]
    split_seed: int | None = None

    def interval(self, question: Mapping[str, Hashable], alpha: float = 0.05,
                 split_seed: int | None = None) -> tuple[float, float]:
        """The recommended interval for the number of records with the values in ``question``, such as
        ``{"sex": "female", "region": "north"}``. ``split_seed`` is needed only if the agency
        published none; choose it before looking at any interval."""
        if self.split_seed is not None and split_seed is not None:
            raise ValueError("The agency published a split seed; another one would lose the guarantee.")
        seed = self.split_seed if split_seed is None else split_seed
        if seed is None:
            raise ValueError("The release has no split seed: choose one before looking at any interval.")
        names = list(self.attributes)
        for name, value in question.items():
            if name not in self.attributes:
                raise ValueError(f"Unknown attribute {name!r}.")
            if value not in self.attributes[name]:
                raise ValueError(f"Unknown value {value!r} of {name!r}; it has {list(self.attributes[name])}.")
        scope = tuple(sorted(names.index(name) for name in question))
        cell = tuple(self.attributes[names[v]].index(question[names[v]]) for v in scope)
        return count_interval(self.release, scope, cell, seed, alpha)

    def save(self, path: Path | str) -> None:
        release, names = self.release, list(self.attributes)
        comp = release.compression
        described = []
        for v, (name, values) in enumerate(self.attributes.items()):
            codes = comp.maps[v]
            moved = not np.array_equal(codes, np.arange(len(values)))
            merged = [value for value, code in zip(values, codes) if moved and code == codes.max()]
            described.append({"name": name, "values": list(values)} | ({"merged": merged} if merged else {}))
        content = {"attributes": described, "tables": [
            {"attributes": [names[v] for v in edge],
             "counts": counts.reshape([comp.cardinalities[v] for v in edge]).tolist()}
            for edge, counts in zip(release.edges, release.twoway)], "stddev": release.twoway_stddev,
            "noise": "discrete Gaussian" if release.discrete else "Gaussian"}
        if isinstance(release, MSTRelease):
            content["one_way"] = {"counts": {name: counts.tolist() for name, counts in zip(names, release.oneway)},
                                  "stddev": release.oneway_stddev}
        content["rho"] = release.rho
        if self.split_seed is not None:
            content["split_seed"] = self.split_seed
        Path(path).write_text(json.dumps(content, indent=1))

    @classmethod
    def load(cls, path: Path | str) -> PublishedRelease:
        content = json.loads(Path(path).read_text())
        attributes = {a["name"]: tuple(a["values"]) for a in content["attributes"]}
        names, maps = list(attributes), []
        for described in content["attributes"]:
            merged = described.get("merged", [])
            kept = [value for value in described["values"] if value not in merged]
            maps.append(np.array([len(kept) if value in merged else kept.index(value)
                                  for value in described["values"]], dtype=np.int64))
        comp = Compression(tuple(maps))
        edges, twoway = [], []
        for table in content["tables"]:
            order = np.argsort([names.index(name) for name in table["attributes"]])
            edge = tuple(names.index(table["attributes"][i]) for i in order)
            counts = np.array(table["counts"], dtype=np.float64).transpose(order)
            if counts.shape != tuple(comp.cardinalities[v] for v in edge):
                raise ValueError(f"The table of {table['attributes']} has shape {counts.shape}, which does not "
                                 "match the values of its attributes.")
            edges.append(edge)
            twoway.append(counts.ravel())
        noise = content.get("noise", "Gaussian")
        if noise not in ("Gaussian", "discrete Gaussian"):
            raise ValueError(f"Unknown noise {noise!r}.")
        fields = {"cardinalities": tuple(len(values) for values in attributes.values()), "rho": content["rho"],
                  "compression": comp, "edges": tuple(edges), "twoway": tuple(twoway),
                  "twoway_stddev": content["stddev"], "discrete": noise == "discrete Gaussian"}
        if "one_way" in content:
            oneway = content["one_way"]
            release = MSTRelease(**fields, oneway=tuple(np.array(oneway["counts"][n], dtype=np.float64) for n in names),
                                 oneway_stddev=oneway["stddev"])
        else:
            release = TreeRelease(**fields)
        return cls(release, attributes, content.get("split_seed"))
