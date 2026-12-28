"""Whole-number noise for a release, and how an analyst certifies on it.

Gaussian noise in floating point can reveal the exact count through the last digits of a sum
(Mironov, CCS 2012). ``sample`` draws the discrete Gaussian, with mass proportional to
exp(-n^2 / (2 sigma^2)) on the integers, exactly and with integer arithmetic only (Canonne, Kamath &
Steinke, NeurIPS 2020, Algorithms 1 to 3). It gives the same zCDP guarantee as Gaussian noise.

The certificates are proved for Gaussian noise. The analyst adds an independent N(0, 1) draw to every
published count. The density of the sum is at most ``density_ratio`` times that of
N(0, sigma^2 + 1) in every cell, so an event has at most ``density_ratio ** cells`` times its
Gaussian probability (manuscript, Appendix A.4).
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

GRID = 1024  # the variance is rounded up to a multiple of 1 / GRID


def variance_on_grid(stddev: float) -> Fraction:
    """The smallest multiple of 1 / GRID that is at least stddev^2."""
    return Fraction(math.ceil(Fraction(stddev) ** 2 * GRID), GRID)


def _below(m: int, rng: np.random.Generator) -> int:
    """Uniform on 0, ..., m - 1."""
    bits = (m - 1).bit_length()
    size = (bits + 7) // 8
    while True:
        draw = int.from_bytes(rng.bytes(size), "little") >> (8 * size - bits)
        if draw < m:
            return draw


def _bernoulli_exp(numerator: int, denominator: int, rng: np.random.Generator) -> bool:
    """True with probability exp(-numerator / denominator)."""
    while numerator > denominator:
        if not _bernoulli_exp(1, 1, rng):
            return False
        numerator -= denominator
    k = 1
    while _below(denominator * k, rng) < numerator:
        k += 1
    return k % 2 == 1


def _laplace(scale: int, rng: np.random.Generator) -> int:
    """Mass proportional to exp(-|n| / scale) on the integers."""
    while True:
        remainder = _below(scale, rng)
        if not _bernoulli_exp(remainder, scale, rng):
            continue
        quotient = 0
        while _bernoulli_exp(1, 1, rng):
            quotient += 1
        size, negative = remainder + scale * quotient, _below(2, rng) == 1
        if size or not negative:
            return -size if negative else size


def sample(variance: Fraction, size: int, rng: np.random.Generator) -> np.ndarray:
    """``size`` independent discrete Gaussians with parameter sigma^2 = variance."""
    a, b = variance.numerator, variance.denominator
    scale = math.isqrt(a // b) + 1
    draws = np.empty(size, dtype=np.int64)
    for i in range(size):
        while True:
            n = _laplace(scale, rng)
            if _bernoulli_exp((abs(n) * scale * b - a) ** 2, 2 * a * b * scale**2, rng):
                break
        draws[i] = n
    return draws


def density_ratio(stddev: float) -> float:
    """Largest ratio of the density of discrete Gaussian + N(0, 1) to that of N(0, stddev^2 + 1)."""
    s2 = stddev**2 / (stddev**2 + 1)
    return 1 + 2 * sum(math.exp(-2 * math.pi**2 * j**2 * s2) for j in range(1, 20))
