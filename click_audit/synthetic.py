"""Synthetic click datasets with KNOWN ground truth.

Every generator returns (df, numeric_cols, categorical_cols) where df contains
a binary `click` column. Because the true click mechanism is written by hand,
these datasets are used to VERIFY that the audit recovers the truth -- both in
the demos (`python -m click_audit.sufficiency`) and in the unit tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _clicks(logit: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw Bernoulli clicks from a log-odds array."""
    return rng.binomial(1, 1.0 / (1.0 + np.exp(-logit)))


# ----------------------------------------------------------------------
def make_pathology_demo(n: int = 20_000, seed: int = 7):
    """The flagship dataset: one feature per analysis pathology.

    Ground truth of the click mechanism:
      f_price          real linear negative effect
      f_price_dup      = 7.2*price + noise (r ~ 0.97), NO effect of its own
                        -> redundancy / credit tug-of-war
      f_rating         real linear positive effect
      f_popularity     ~ 0.75-correlated with rating, NO effect of its own
                        -> proxy feature (dies after adjustment)
      f_novelty        inverted-U effect, peak at 5
                        -> invisible to mean/rank tests and to linear logit
      f_delivery_days  hurts clicks ONLY on mobile (pure interaction)
      f_noise          nothing
      brand            real level effects; device: no main effect
    """
    rng = np.random.default_rng(seed)
    price = rng.gamma(4, 25, n)
    price_dup = price * 7.2 + rng.normal(0, 90, n)
    rating = np.clip(rng.normal(4.0, 0.6, n), 1, 5)
    z_r = (rating - rating.mean()) / rating.std()
    popularity = 50 + 15 * (0.75 * z_r + rng.normal(0, 0.6614, n))
    novelty = rng.uniform(0, 10, n)
    delivery = rng.integers(1, 10, n).astype(float)
    noise = rng.normal(0, 1, n)
    brand = rng.choice(["acme", "globex", "initech", "umbrella"], n,
                       p=[.4, .3, .2, .1])
    device = rng.choice(["mobile", "desktop", "tablet"], n, p=[.6, .3, .1])
    brand_eff = {"acme": 0.3, "globex": 0.0, "initech": -0.3, "umbrella": 0.6}

    logit = (-2.1
             - 0.012 * (price - 100)
             + 0.9 * (rating - 4.0)
             + 0.5 - 0.055 * (novelty - 5.0) ** 2
             - 0.16 * (delivery - 5.0) * (device == "mobile")
             + pd.Series(brand).map(brand_eff).to_numpy())

    df = pd.DataFrame({
        "f_price": price, "f_price_dup": price_dup, "f_rating": rating,
        "f_popularity": popularity, "f_novelty": novelty,
        "f_delivery_days": delivery, "f_noise": noise,
        "brand": brand, "device": device, "click": _clicks(logit, rng)})
    num = ["f_price", "f_price_dup", "f_rating", "f_popularity",
           "f_novelty", "f_delivery_days", "f_noise"]
    return df, num, ["brand", "device"]


# ------------------------------------------------- sufficiency scenarios
def make_healthy(n: int = 60_000, seed: int = 1):
    """Plenty of rows, plenty of clicks, full coverage -> should PASS."""
    r = np.random.default_rng(seed)
    price = r.gamma(4, 25, n)
    rating = np.clip(r.normal(4, .6, n), 1, 5)
    novelty = r.uniform(0, 10, n)
    brand = r.choice([f"b{i}" for i in range(8)], n,
                     p=[.25, .2, .15, .12, .1, .08, .06, .04])
    device = r.choice(["mobile", "desktop", "tablet"], n, p=[.6, .3, .1])
    beff = dict(zip([f"b{i}" for i in range(8)], r.normal(0, .25, 8)))
    lg = (-2.2 - 0.01 * (price - 100) + 0.8 * (rating - 4)
          + 0.4 - 0.05 * (novelty - 5) ** 2
          + pd.Series(brand).map(beff).to_numpy())
    df = pd.DataFrame({"f_price": price, "f_rating": rating,
                       "f_novelty": novelty, "brand": brand, "device": device,
                       "click": _clicks(lg, r)})
    return df, ["f_price", "f_rating", "f_novelty"], ["brand", "device"]


def make_rare_clicks(n: int = 4_000, seed: int = 2):
    """CTR ~0.8%, tiny n -> ~30 clicks: fails precision, EPV, power."""
    r = np.random.default_rng(seed)
    price = r.gamma(4, 25, n)
    rating = np.clip(r.normal(4, .6, n), 1, 5)
    quality = r.normal(0, 1, n)
    brand = r.choice([f"b{i}" for i in range(5)], n)
    device = r.choice(["mobile", "desktop", "tablet"], n, p=[.6, .3, .1])
    lg = -4.9 - 0.006 * (price - 100) + 0.5 * (rating - 4) + 0.2 * quality
    df = pd.DataFrame({"f_price": price, "f_rating": rating,
                       "f_quality": quality, "brand": brand, "device": device,
                       "click": _clicks(lg, r)})
    return df, ["f_price", "f_rating", "f_quality"], ["brand", "device"]


def make_long_tail(n: int = 30_000, n_brands: int = 300, seed: int = 3):
    """300 Zipf-distributed brand levels -> most levels lack clicks."""
    r = np.random.default_rng(seed)
    shares = 1 / np.arange(1, n_brands + 1) ** 1.15
    shares /= shares.sum()
    brand = r.choice([f"b{i}" for i in range(n_brands)], n, p=shares)
    price = r.gamma(4, 25, n)
    rating = np.clip(r.normal(4, .6, n), 1, 5)
    beff = dict(zip([f"b{i}" for i in range(n_brands)],
                    r.normal(0, .3, n_brands)))
    lg = (-2.9 - 0.008 * (price - 100) + 0.6 * (rating - 4)
          + pd.Series(brand).map(beff).to_numpy())
    df = pd.DataFrame({"f_price": price, "f_rating": rating, "brand": brand,
                       "click": _clicks(lg, r)})
    return df, ["f_price", "f_rating"], ["brand"]


def make_range_gap(n: int = 25_000, seed: int = 4):
    """Training covers price 10..60 only, and novelty has an internal hole.

    Use pred_ranges={"f_price": (10, 200), "f_novelty": (0, 10)} to expose it.
    """
    r = np.random.default_rng(seed)
    price = r.uniform(10, 60, n)
    novelty = np.concatenate([r.uniform(0, 3, n // 2),
                              r.uniform(7, 10, n - n // 2)])
    rating = np.clip(r.normal(4, .6, n), 1, 5)
    device = r.choice(["mobile", "desktop"], n, p=[.6, .4])
    lg = -2.3 - 0.02 * (price - 35) + 0.7 * (rating - 4)
    df = pd.DataFrame({"f_price": price, "f_novelty": novelty,
                       "f_rating": rating, "device": device,
                       "click": _clicks(lg, r)})
    return df, ["f_price", "f_novelty", "f_rating"], ["device"]


def make_rich_small(n: int = 2_500, seed: int = 5):
    """Strong learnable signal but few rows -> learning curve rises."""
    r = np.random.default_rng(seed)
    price = r.gamma(4, 25, n)
    rating = np.clip(r.normal(4, .6, n), 1, 5)
    novelty = r.uniform(0, 10, n)
    delivery = r.integers(1, 10, n).astype(float)
    device = r.choice(["mobile", "desktop", "tablet"], n, p=[.6, .3, .1])
    lg = (-2.1 - 0.012 * (price - 100) + 0.9 * (rating - 4)
          + 0.5 - 0.055 * (novelty - 5) ** 2
          - 0.16 * (delivery - 5) * (device == "mobile"))
    df = pd.DataFrame({"f_price": price, "f_rating": rating,
                       "f_novelty": novelty, "f_delivery_days": delivery,
                       "device": device, "click": _clicks(lg, r)})
    return df, ["f_price", "f_rating", "f_novelty", "f_delivery_days"], ["device"]


def make_weak_features(n: int = 40_000, seed: int = 6):
    """Plenty of rows, nearly useless features -> flat low learning curve."""
    r = np.random.default_rng(seed)
    x1, x2, x3 = r.normal(0, 1, n), r.normal(0, 1, n), r.normal(0, 1, n)
    device = r.choice(["mobile", "desktop"], n, p=[.5, .5])
    lg = -2.45 + 0.06 * x1 + 0.05 * x2 + 0.04 * x3
    df = pd.DataFrame({"f_x1": x1, "f_x2": x2, "f_x3": x3, "device": device,
                       "click": _clicks(lg, r)})
    return df, ["f_x1", "f_x2", "f_x3"], ["device"]


def SCENARIOS():
    """title -> (df, numeric_cols, categorical_cols, pred_ranges) for demos."""
    out = {}
    for title, maker, ranges in [
        ("A. healthy (should PASS)", make_healthy, None),
        ("B. rare clicks, small n (FAIL precision/EPV/power)",
         make_rare_clicks, None),
        ("C. 300 long-tail brand levels (FAIL levels & EPV)",
         make_long_tail, None),
        ("D. prediction range wider than training (FAIL ranges)",
         make_range_gap, {"f_price": (10, 200), "f_novelty": (0, 10)}),
        ("E. rich signal, only 2,500 rows (curve rises; power demands more)",
         make_rich_small, None),
        ("F. 40k rows, useless features (flat curve -> missing FEATURES)",
         make_weak_features, None),
    ]:
        df, num, cat = maker()
        out[title] = (df, num, cat, ranges)
    return out
