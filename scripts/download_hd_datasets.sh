#!/usr/bin/env bash
# Download the discretized benchmark datasets of the marginal-release literature
# (McKenna et al., AIM, VLDB 2022) from github.com/ryan112358/hd-datasets.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw/hd-datasets
for d in adult salary msnbc fire nltcs titanic; do
  for f in "$d.csv" "$d-domain.json"; do
    curl -sSfL -o "data/raw/hd-datasets/$f" \
      "https://raw.githubusercontent.com/ryan112358/hd-datasets/master/clean/$f"
  done
done
sha256sum data/raw/hd-datasets/*.csv data/raw/hd-datasets/*.json
