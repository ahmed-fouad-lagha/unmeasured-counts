#!/usr/bin/env bash
# Download the discretized benchmark datasets of the marginal-release literature
# (McKenna et al., AIM, VLDB 2022) from github.com/ryan112358/hd-datasets and check them
# against data/hd-datasets.sha256.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p hd-datasets
for d in adult fire msnbc nltcs titanic; do
  for f in "$d.csv" "$d-domain.json"; do
    curl -sSfL -o "hd-datasets/$f" "https://raw.githubusercontent.com/ryan112358/hd-datasets/master/clean/$f"
  done
done
sha256sum -c --ignore-missing hd-datasets.sha256
