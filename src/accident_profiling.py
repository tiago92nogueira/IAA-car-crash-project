"""Multivariate accident profiling utilities (CRISP-DM: Data Preparation + Modelling).

This module is shared by Notebook 02 (feature construction) and the accident-profiling
clustering notebook (modelling, validation and interpretation). Keeping the category
harmonisation and the distance definition in one place guarantees that both notebooks
use exactly the same preprocessing.

Design summary
--------------
* Every accident is described by a small set of *circumstance* features: road
  environment, junction type, traffic regime, road alignment, lighting, weather,
  road-surface grip, accident nature and the posted speed limit.
* Nominal variables are never converted into arbitrary integers that are then
  treated as continuous. Categorical dissimilarity is a (weighted) simple-matching
  mismatch; the only numeric feature (speed limit) uses a squared standardised
  difference.
* ``balanced`` weighting makes every feature contribute, on average, one unit to the
  dissimilarity between two randomly chosen accidents. Without it, variables with many
  evenly-spread categories (e.g. accident nature) would dominate the distance, and
  near-constant variables would be ignored.
* ``MixedFeatureSpace.embed`` produces a dense Euclidean embedding whose squared
  distances equal the K-Prototypes dissimilarity for complete records. This lets
  K-Means, K-Prototypes and the internal validation indices share one geometry.
* Severity and casualty counts are deliberately *not* features. They are used only
  after clustering, for external characterisation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Category harmonisation
# ---------------------------------------------------------------------------

UNDEFINED_TOKENS = {"NÃO DEFINIDO", "NAO DEFINIDO", "Não definido", "NÃO DEFINIDA", ""}

MOTORWAY_TYPES = {
    "A - Auto-Estrada",
    "IP- Itinerário Principal",
    "IC - Itinerário Complementar",
}
URBAN_STREET_TYPES = {"Arruamento"}
OTHER_ROAD_TYPES = {
    "EN - Estrada Nacional",
    "EM - Estrada Municipal",
    "ER - Estrada Regional",
    "VAR - Variante",
    "EF - Estrada Florestal",
    "PNT - Ponte",
    "Outra Via",
}

INTERSECTION_MAP = {
    "Fora da intersecção": "Not at a junction",
    "Em entroncamento": "T-junction / crossroads",
    "Em cruzamento": "T-junction / crossroads",
    "Em interseção de nível": "T-junction / crossroads",
    "Em interseção desnívelada": "T-junction / crossroads",
    "Em passagem de nível": "T-junction / crossroads",
    "Em rotunda": "Roundabout",
    "Em via de aceleração": "Slip road / merge lane",
    "Em via de desaceleração": "Slip road / merge lane",
    "Em ramo de ligação - entrada": "Slip road / merge lane",
    "Em ramo de ligação - saída": "Slip road / merge lane",
}

TRAFFIC_REGIME_MAP = {
    "Dois sentidos": "Two-way",
    "Sentido único": "One-way / reversible",
    "Reversível": "One-way / reversible",
}

ALIGNMENT_MAP = {"Recta": "Straight", "Curva": "Curve"}

LIGHTING_MAP = {
    "Em pleno dia": "Daylight",
    "Pleno dia": "Daylight",
    # Sun glare: two source spellings of the same category. Too rare (0.8%) to be a
    # stable profile level on its own, and it is a daylight condition.
    "Sol encandeante": "Daylight",
    "Sol escandeante": "Daylight",
    "Aurora ou crepúsculo": "Dawn / dusk",
    "Noite, com iluminação": "Night, lit",
    "Noite, sem iluminação": "Night, unlit",
}

WEATHER_MAP = {
    "Bom tempo": "Clear",
    "Chuva": "Rain",
    "Nevoeiro": "Fog / other adverse",
    "Vento Forte": "Fog / other adverse",
    "Granizo": "Fog / other adverse",
    "Neve": "Fog / other adverse",
    "Nuvem de fumo": "Fog / other adverse",
}

ROAD_GRIP_MAP = {
    "Seco e limpo": "Dry and clean",
    "Molhado": "Wet / damp",
    "Húmido": "Wet / damp",
    "Com água acumulada na faixa de rodagem": "Wet / damp",
    "Com gravilha ou areia": "Contaminated (gravel, oil, ice, mud)",
    "Com óleo": "Contaminated (gravel, oil, ice, mud)",
    "Com gelo, geada ou neve": "Contaminated (gravel, oil, ice, mud)",
    "Com lama": "Contaminated (gravel, oil, ice, mud)",
}

NATURE_MAP = {
    "Atropelamento de peões": "Pedestrian hit",
    "Atropelamento com fuga": "Pedestrian hit",
    "Despiste simples": "Run-off-road / loss of control",
    "Despiste com capotamento": "Run-off-road / loss of control",
    "Despiste sem dispositivo de retenção": "Run-off-road / loss of control",
    "Despiste com dispositivo de retenção": "Run-off-road / loss of control",
    "Despiste com colisão com veículo imobil. ou obstáculo": "Run-off-road / loss of control",
    "Despiste com transposição do dispositivo de retenção lateral": "Run-off-road / loss of control",
    "Despiste com fuga": "Run-off-road / loss of control",
    "Colisão frontal": "Head-on collision",
    "Colisão lateral com outro veículo em movimento": "Side collision",
    "Colisão traseira com outro veículo em movimento": "Rear-end / chain collision",
    "Colisão choque em cadeia": "Rear-end / chain collision",
    "Colisão com outras situações": "Other collision (obstacle, parked, animal, hit-and-run)",
    "Colisão com veiculo ou obstáculo na faixa de rodagem": "Other collision (obstacle, parked, animal, hit-and-run)",
    "Colisão com fuga": "Other collision (obstacle, parked, animal, hit-and-run)",
    "Atropelamento de animais": "Other collision (obstacle, parked, animal, hit-and-run)",
}

PROFILE_CATEGORICAL = [
    "road_environment",
    "junction_type",
    "traffic_regime_group",
    "road_alignment",
    "lighting_group",
    "weather_group",
    "road_grip_group",
    "accident_nature",
]
PROFILE_NUMERIC = ["speed_limit"]
PROFILE_FEATURES = PROFILE_CATEGORICAL + PROFILE_NUMERIC

FEATURE_LABELS = {
    "road_environment": "Road environment",
    "junction_type": "Junction type",
    "traffic_regime_group": "Traffic regime",
    "road_alignment": "Road alignment",
    "lighting_group": "Lighting",
    "weather_group": "Weather",
    "road_grip_group": "Road grip",
    "accident_nature": "Accident nature",
    "speed_limit": "Speed limit (km/h)",
    "speed_band": "Speed limit band",
}

CATEGORY_ORDER = {
    "road_environment": [
        "Urban street",
        "Road through built-up area",
        "Road outside built-up area",
        "Motorway / expressway",
    ],
    "junction_type": [
        "Not at a junction",
        "T-junction / crossroads",
        "Roundabout",
        "Slip road / merge lane",
    ],
    "traffic_regime_group": ["Two-way", "One-way / reversible"],
    "road_alignment": ["Straight", "Curve"],
    "lighting_group": ["Daylight", "Dawn / dusk", "Night, lit", "Night, unlit"],
    "weather_group": ["Clear", "Rain", "Fog / other adverse"],
    "road_grip_group": [
        "Dry and clean",
        "Wet / damp",
        "Contaminated (gravel, oil, ice, mud)",
    ],
    "accident_nature": [
        "Side collision",
        "Rear-end / chain collision",
        "Head-on collision",
        "Other collision (obstacle, parked, animal, hit-and-run)",
        "Run-off-road / loss of control",
        "Pedestrian hit",
    ],
    "speed_band": ["≤ 40", "50", "60–80", "90–100", "≥ 110"],
}

SPEED_MIN_PLAUSIBLE = 10.0


def _clean_text(series: pd.Series) -> pd.Series:
    """Return a string series where explicit 'undefined' tokens become missing."""
    out = series.astype("string").str.strip()
    return out.where(~out.isin(UNDEFINED_TOKENS))


def _map_with_audit(series: pd.Series, mapping: dict, name: str, audit: list) -> pd.Series:
    clean = _clean_text(series)
    mapped = clean.map(mapping)
    unmapped = clean.notna() & mapped.isna()
    audit.append({
        "feature": name,
        "source_missing": int(series.isna().sum()),
        "source_undefined": int((series.notna() & clean.isna()).sum()),
        "unmapped_values_set_missing": int(unmapped.sum()),
        "unmapped_examples": ", ".join(sorted(clean[unmapped].dropna().unique()[:5])),
    })
    return mapped.astype("string")


def build_road_environment(road_type: pd.Series, location: pd.Series) -> pd.Series:
    """Combine road type and built-up-area location into one road-environment feature.

    ``road_type`` and ``location`` are strongly associated (Cramér's V ~0.74: every
    urban street is inside a locality, every motorway outside). Using both would count
    the same information twice, so they are merged into four interpretable levels.
    """
    rt = _clean_text(road_type)
    loc = _clean_text(location)
    out = pd.Series(pd.NA, index=road_type.index, dtype="string")
    out[rt.isin(MOTORWAY_TYPES)] = "Motorway / expressway"
    out[rt.isin(URBAN_STREET_TYPES)] = "Urban street"
    other = rt.isin(OTHER_ROAD_TYPES)
    out[other & loc.eq("Dentro das localidades")] = "Road through built-up area"
    out[other & loc.eq("Fora das localidades")] = "Road outside built-up area"
    return out


def clean_speed(series: pd.Series) -> pd.Series:
    speed = pd.to_numeric(series, errors="coerce").astype(float)
    return speed.where(speed >= SPEED_MIN_PLAUSIBLE)


def speed_band(speed: pd.Series) -> pd.Series:
    bins = [-np.inf, 45, 55, 85, 105, np.inf]
    return pd.cut(speed, bins=bins, labels=CATEGORY_ORDER["speed_band"]).astype("string")


def prepare_profiling_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the accident-profiling feature table from the harmonised accident table.

    Returns ``(features, audit)``. ``features`` has one row per input row (same index)
    with the engineered profiling variables. Missing and 'NÃO DEFINIDO' values stay
    missing: they are not imputed and not turned into an 'Unknown' category, because an
    'Unknown' level would make accidents cluster together merely because a field was
    not filled in. The clustering distance simply ignores unobserved features.

    The only imputation is a documented domain rule: when the local speed limit is
    missing or implausible (< 10 km/h), the general speed limit of the road is used,
    because the general limit is the legally applicable limit in the absence of a local
    sign. The two fields agree in 91% of accidents.
    """
    audit: list[dict] = []
    out = pd.DataFrame(index=frame.index)

    out["road_environment"] = build_road_environment(frame["road_type"], frame["location"])
    audit.append({
        "feature": "road_environment",
        "source_missing": int(frame["road_type"].isna().sum() + frame["location"].isna().sum()),
        "source_undefined": 0,
        "unmapped_values_set_missing": int(out["road_environment"].isna().sum()),
        "unmapped_examples": "road_type values that are not road types (e.g. shoulder labels)",
    })
    out["junction_type"] = _map_with_audit(frame["intersection"], INTERSECTION_MAP, "junction_type", audit)
    out["traffic_regime_group"] = _map_with_audit(frame["traffic_regime"], TRAFFIC_REGIME_MAP, "traffic_regime_group", audit)
    out["road_alignment"] = _map_with_audit(frame["trace_1"], ALIGNMENT_MAP, "road_alignment", audit)
    out["lighting_group"] = _map_with_audit(frame["lighting"], LIGHTING_MAP, "lighting_group", audit)
    out["weather_group"] = _map_with_audit(frame["weather"], WEATHER_MAP, "weather_group", audit)
    out["road_grip_group"] = _map_with_audit(frame["road_grip"], ROAD_GRIP_MAP, "road_grip_group", audit)
    out["accident_nature"] = _map_with_audit(frame["nature"], NATURE_MAP, "accident_nature", audit)

    local = clean_speed(frame["speed_local"])
    general = clean_speed(frame["speed_general"])
    out["speed_limit"] = local.fillna(general)
    out["speed_limit_imputed_from_general"] = local.isna() & general.notna()
    out["speed_band"] = speed_band(out["speed_limit"])
    audit.append({
        "feature": "speed_limit",
        "source_missing": int(pd.to_numeric(frame["speed_local"], errors="coerce").isna().sum()),
        "source_undefined": int((pd.to_numeric(frame["speed_local"], errors="coerce") < SPEED_MIN_PLAUSIBLE).sum()),
        "unmapped_values_set_missing": int(out["speed_limit"].isna().sum()),
        "unmapped_examples": f"{int(out['speed_limit_imputed_from_general'].sum())} filled from speed_general",
    })

    audit_df = pd.DataFrame(audit)
    audit_df["final_missing"] = [int(out[f].isna().sum()) for f in audit_df["feature"]]
    audit_df["final_missing_pct"] = audit_df["final_missing"] / len(out) * 100
    return out, audit_df


# ---------------------------------------------------------------------------
# 2. Mixed-type feature space
# ---------------------------------------------------------------------------

@dataclass
class MixedFeatureSpace:
    """Encodes accidents for mixed categorical/numeric clustering.

    Dissimilarity between accidents x and y (features observed in both)::

        d(x, y) = sum_j w_j * [x_j != y_j]  +  sum_m v_m * (z_xm - z_ym)^2

    with z the standardised numeric value. With ``weighting='balanced'``,
    ``w_j = 1 / (1 - sum_l p_jl^2)`` (inverse Gini impurity, i.e. the inverse of the
    probability that two random accidents differ on feature j) and ``v_m = 1/2``
    (because E[(z_x - z_y)^2] = 2). Each feature therefore contributes on average one
    unit to the distance between two random accidents. With ``weighting='uniform'``,
    ``w_j = 1`` and ``v_m = 1/2``.
    """

    categorical: list[str]
    numeric: list[str]
    weighting: str = "balanced"
    category_order: dict = field(default_factory=lambda: dict(CATEGORY_ORDER))

    def fit(self, frame: pd.DataFrame) -> "MixedFeatureSpace":
        self.levels_: dict[str, list[str]] = {}
        self.cat_weights_ = np.ones(len(self.categorical))
        self.gini_ = np.zeros(len(self.categorical))
        for j, col in enumerate(self.categorical):
            observed = frame[col].dropna().astype(str)
            order = [lvl for lvl in self.category_order.get(col, []) if lvl in set(observed)]
            extra = sorted(set(observed) - set(order))
            self.levels_[col] = order + extra
            p = observed.value_counts(normalize=True).to_numpy()
            self.gini_[j] = 1.0 - float((p ** 2).sum())
            if self.weighting == "balanced":
                self.cat_weights_[j] = 1.0 / self.gini_[j]
        self.num_mean_ = np.array([frame[c].astype(float).mean() for c in self.numeric])
        self.num_std_ = np.array([frame[c].astype(float).std() for c in self.numeric])
        self.num_weights_ = np.full(len(self.numeric), 0.5)
        return self

    # -- representations -------------------------------------------------
    def codes(self, frame: pd.DataFrame) -> np.ndarray:
        """Integer category codes (n, p_cat); -1 marks a missing value.

        The integers are *labels only*: they are compared for equality, never subtracted.
        """
        out = np.full((len(frame), len(self.categorical)), -1, dtype=np.int16)
        for j, col in enumerate(self.categorical):
            cat = pd.Categorical(frame[col].astype("string"), categories=self.levels_[col])
            out[:, j] = cat.codes
        return out

    def numeric_z(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.numeric:
            return np.zeros((len(frame), 0))
        x = frame[self.numeric].astype(float).to_numpy()
        return (x - self.num_mean_) / self.num_std_

    def embed(self, frame: pd.DataFrame | None = None, codes=None, z=None) -> np.ndarray:
        """Dense Euclidean embedding: squared distance == d(x, y) for complete records.

        One-hot blocks are scaled by sqrt(w_j / 2), so a mismatch on feature j adds w_j
        regardless of how many levels the feature has. Missing categorical values become
        an all-zero block; missing numeric values become 0 (the mean).
        """
        if codes is None:
            codes = self.codes(frame)
        if z is None:
            z = self.numeric_z(frame)
        blocks = []
        for j, col in enumerate(self.categorical):
            L = len(self.levels_[col])
            block = np.zeros((len(codes), L), dtype=np.float32)
            ok = codes[:, j] >= 0
            block[np.flatnonzero(ok), codes[ok, j]] = np.sqrt(self.cat_weights_[j] / 2.0)
            blocks.append(block)
        if z.shape[1]:
            blocks.append((np.nan_to_num(z, nan=0.0) * np.sqrt(self.num_weights_)).astype(np.float32))
        return np.hstack(blocks)

    def block_slices(self) -> list[slice]:
        """Column slice of each original feature inside the embedding."""
        slices, start = [], 0
        for col in self.categorical:
            L = len(self.levels_[col])
            slices.append(slice(start, start + L))
            start += L
        for _ in self.numeric:
            slices.append(slice(start, start + 1))
            start += 1
        return slices

    def observed_mask(self, codes, z) -> np.ndarray:
        """(n, n_features) boolean: is each original feature observed?"""
        obs = [codes[:, j] >= 0 for j in range(codes.shape[1])]
        obs += [~np.isnan(z[:, m]) for m in range(z.shape[1])]
        return np.column_stack(obs)

    def partial_sq_distances(self, emb, observed, centers) -> np.ndarray:
        """Squared distance to each centre using only the features observed in each record.

        Used to assign incomplete accidents: an unobserved feature contributes nothing,
        instead of being treated as an all-zero one-hot block (which would bias the
        assignment towards centres with small block norms).
        """
        d = np.zeros((len(emb), len(centers)))
        for f, sl in enumerate(self.block_slices()):
            diff = ((emb[:, None, sl] - centers[None, :, sl]) ** 2).sum(axis=2)
            d += diff * observed[:, f][:, None]
        return d

    def embedding_feature_names(self) -> list[str]:
        names = [f"{c}={lvl}" for c in self.categorical for lvl in self.levels_[c]]
        return names + list(self.numeric)

    def weights_table(self) -> pd.DataFrame:
        rows = [{
            "feature": c, "type": "categorical", "levels": len(self.levels_[c]),
            "prob_two_random_accidents_differ": self.gini_[j], "weight": self.cat_weights_[j],
        } for j, c in enumerate(self.categorical)]
        rows += [{
            "feature": c, "type": "numeric (standardised)", "levels": np.nan,
            "prob_two_random_accidents_differ": np.nan, "weight": self.num_weights_[m],
            "mean": self.num_mean_[m], "std": self.num_std_[m],
        } for m, c in enumerate(self.numeric)]
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. K-Prototypes (Huang, 1997/1998), vectorised with NumPy
# ---------------------------------------------------------------------------

class KPrototypes:
    """K-Prototypes clustering for categorical codes + standardised numeric values.

    Prototypes hold the *mode* of each categorical feature and the *mean* of each numeric
    feature. Records are assigned to the prototype with the smallest weighted
    dissimilarity (see ``MixedFeatureSpace``). Missing values are skipped in the
    distance (they contribute 0 to every prototype, so they never decide the assignment)
    and are ignored when modes and means are updated. Initialisation uses k-means++
    style seeding with the same dissimilarity. The best of ``n_init`` runs (lowest total
    cost) is kept.
    """

    def __init__(self, n_clusters, cat_weights, num_weights, n_levels, n_init=5,
                 max_iter=60, tol=1e-4, init_sample=20_000, random_state=None):
        self.n_clusters = int(n_clusters)
        self.cat_weights = np.asarray(cat_weights, dtype=float)
        self.num_weights = np.asarray(num_weights, dtype=float)
        self.n_levels = list(n_levels)
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.init_sample = init_sample
        self.random_state = random_state

    # distance of every record to every prototype -> (n, k)
    def _dist(self, codes, z, modes, means):
        n, k = len(codes), len(modes)
        d = np.zeros((n, k), dtype=np.float64)
        for j in range(codes.shape[1]):
            cj = codes[:, j]
            mism = (cj[:, None] != modes[None, :, j]) & (cj[:, None] >= 0)
            d += self.cat_weights[j] * mism
        for m in range(z.shape[1]):
            diff = z[:, m][:, None] - means[None, :, m]
            d += self.num_weights[m] * np.nan_to_num(diff ** 2, nan=0.0)
        return d

    def _init(self, codes, z, rng):
        n = len(codes)
        pool = rng.choice(n, size=min(self.init_sample, n), replace=False)
        pc, pz = codes[pool], z[pool]
        first = rng.integers(len(pool))
        modes = [pc[first]]
        means = [np.nan_to_num(pz[first], nan=0.0)]
        dmin = self._dist(pc, pz, np.array(modes), np.array(means))[:, 0]
        for _ in range(1, self.n_clusters):
            prob = dmin / dmin.sum() if dmin.sum() > 0 else None
            idx = rng.choice(len(pool), p=prob)
            modes.append(pc[idx])
            means.append(np.nan_to_num(pz[idx], nan=0.0))
            dnew = self._dist(pc, pz, np.array([pc[idx]]), np.array([means[-1]]))[:, 0]
            dmin = np.minimum(dmin, dnew)
        return np.array(modes, dtype=np.int16), np.array(means, dtype=float)

    def _update(self, codes, z, labels, modes_old, means_old):
        k = self.n_clusters
        modes = modes_old.copy()
        means = means_old.copy()
        for j, L in enumerate(self.n_levels):
            cj = codes[:, j]
            ok = cj >= 0
            counts = np.bincount(labels[ok] * L + cj[ok], minlength=k * L).reshape(k, L)
            has = counts.sum(axis=1) > 0
            modes[has, j] = counts[has].argmax(axis=1)
        for m in range(z.shape[1]):
            zm = z[:, m]
            ok = ~np.isnan(zm)
            s = np.bincount(labels[ok], weights=zm[ok], minlength=k)
            c = np.bincount(labels[ok], minlength=k)
            means[c > 0, m] = s[c > 0] / c[c > 0]
        return modes, means

    def _single_run(self, codes, z, rng):
        modes, means = self._init(codes, z, rng)
        labels = None
        for it in range(self.max_iter):
            d = self._dist(codes, z, modes, means)
            new_labels = d.argmin(axis=1)
            # Re-seed empty clusters with the worst-fitted records.
            counts = np.bincount(new_labels, minlength=self.n_clusters)
            if (counts == 0).any():
                cost_each = d[np.arange(len(d)), new_labels]
                worst = np.argsort(cost_each)[::-1]
                for c_empty, rec in zip(np.flatnonzero(counts == 0), worst):
                    modes[c_empty] = codes[rec]
                    means[c_empty] = np.nan_to_num(z[rec], nan=0.0)
                    new_labels[rec] = c_empty
            changed = len(codes) if labels is None else int((new_labels != labels).sum())
            labels = new_labels
            modes, means = self._update(codes, z, labels, modes, means)
            if changed <= self.tol * len(codes):
                break
        d = self._dist(codes, z, modes, means)
        labels = d.argmin(axis=1)
        cost = float(d[np.arange(len(d)), labels].sum())
        return modes, means, labels, cost, it + 1

    def fit(self, codes, z):
        rng = np.random.default_rng(self.random_state)
        best = None
        self.run_costs_ = []
        for _ in range(self.n_init):
            res = self._single_run(codes, z, rng)
            self.run_costs_.append(res[3])
            if best is None or res[3] < best[3]:
                best = res
        self.modes_, self.means_, self.labels_, self.cost_, self.n_iter_ = best
        return self

    def predict(self, codes, z):
        return self._dist(codes, z, self.modes_, self.means_).argmin(axis=1)

    def distance_to_prototype(self, codes, z, labels=None):
        d = self._dist(codes, z, self.modes_, self.means_)
        if labels is None:
            labels = d.argmin(axis=1)
        return d[np.arange(len(d)), labels]


# ---------------------------------------------------------------------------
# 4. Gower distance + k-medoids (sample-based benchmark)
# ---------------------------------------------------------------------------

def gower_matrix(codes: np.ndarray, x_num: np.ndarray, num_ranges: np.ndarray) -> np.ndarray:
    """Classical (unweighted) Gower dissimilarity for a modest sample (O(n^2) memory).

    Categorical: simple mismatch. Numeric: |x - y| / range. Pairs where a feature is
    missing in either record skip that feature (Gower's original definition).
    """
    n = len(codes)
    num = np.zeros((n, n), dtype=np.float32)
    den = np.zeros((n, n), dtype=np.float32)
    for j in range(codes.shape[1]):
        c = codes[:, j]
        ok = c >= 0
        both = ok[:, None] & ok[None, :]
        num += ((c[:, None] != c[None, :]) & both).astype(np.float32)
        den += both.astype(np.float32)
    for m in range(x_num.shape[1]):
        v = x_num[:, m]
        ok = ~np.isnan(v)
        both = ok[:, None] & ok[None, :]
        diff = np.abs(v[:, None] - v[None, :]) / num_ranges[m]
        num += np.where(both, diff, 0).astype(np.float32)
        den += both.astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 0, num / den, 0.0).astype(np.float32)
    np.fill_diagonal(out, 0.0)
    return out


def kmedoids(D: np.ndarray, k: int, n_init: int = 5, max_iter: int = 50, random_state=None):
    """Alternating k-medoids (Park & Jun, 2009) on a precomputed distance matrix.

    k-means++-style seeding; each iteration assigns points to the nearest medoid, then
    replaces each medoid by the member minimising the within-cluster distance sum.
    Returns (medoid_indices, labels, cost).
    """
    rng = np.random.default_rng(random_state)
    n = len(D)
    best = None
    for _ in range(n_init):
        medoids = [int(rng.integers(n))]
        dmin = D[:, medoids[0]].astype(float).copy()
        for _ in range(1, k):
            p = dmin ** 2
            idx = int(rng.choice(n, p=p / p.sum()))
            medoids.append(idx)
            dmin = np.minimum(dmin, D[:, idx])
        medoids = np.array(medoids)
        for _ in range(max_iter):
            labels = D[:, medoids].argmin(axis=1)
            new = medoids.copy()
            for c in range(k):
                members = np.flatnonzero(labels == c)
                if len(members) == 0:
                    continue
                within = D[np.ix_(members, members)].sum(axis=1)
                new[c] = members[within.argmin()]
            if np.array_equal(np.sort(new), np.sort(medoids)):
                medoids = new
                break
            medoids = new
        labels = D[:, medoids].argmin(axis=1)
        cost = float(D[np.arange(n), medoids[labels]].sum())
        if best is None or cost < best[2]:
            best = (medoids, labels, cost)
    return best


def gower_to_medoids(codes, x_num, med_codes, med_num, num_ranges):
    """Gower dissimilarity from each record to each medoid (n, k), for out-of-sample assignment."""
    n, k = len(codes), len(med_codes)
    num = np.zeros((n, k))
    den = np.zeros((n, k))
    for j in range(codes.shape[1]):
        a, b = codes[:, j][:, None], med_codes[:, j][None, :]
        both = (a >= 0) & (b >= 0)
        num += (a != b) & both
        den += both
    for m in range(x_num.shape[1]):
        a, b = x_num[:, m][:, None], med_num[:, m][None, :]
        both = ~np.isnan(a) & ~np.isnan(b)
        num += np.where(both, np.abs(a - b) / num_ranges[m], 0)
        den += both
    return np.where(den > 0, num / np.maximum(den, 1), 0)


# ---------------------------------------------------------------------------
# 5. Post-clustering profiling
# ---------------------------------------------------------------------------

def category_profile(frame: pd.DataFrame, labels, features, cluster_names=None) -> pd.DataFrame:
    """Long table: share of each category within each cluster vs the whole dataset.

    Shares use records with an observed value for that feature as denominator.
    ``lift`` = share in cluster / overall share (over-representation ratio);
    ``diff_pp`` = difference in percentage points.
    """
    labels = pd.Series(np.asarray(labels), index=frame.index, name="cluster")
    rows = []
    for col in features:
        s = frame[col].astype("string")
        ok = s.notna()
        overall = s[ok].value_counts(normalize=True)
        ct = pd.crosstab(labels[ok], s[ok])
        share = ct.div(ct.sum(axis=1), axis=0)
        for cl in share.index:
            for cat in share.columns:
                rows.append({
                    "feature": col, "category": cat, "cluster": cl,
                    "count_in_cluster": int(ct.loc[cl, cat]),
                    "pct_in_cluster": share.loc[cl, cat] * 100,
                    "pct_overall": overall.get(cat, 0.0) * 100,
                })
    out = pd.DataFrame(rows)
    out["diff_pp"] = out["pct_in_cluster"] - out["pct_overall"]
    out["lift"] = out["pct_in_cluster"] / out["pct_overall"].replace(0, np.nan)
    if cluster_names is not None:
        out["cluster_name"] = out["cluster"].map(cluster_names)
    return out


def distinguishing_traits(profile: pd.DataFrame, cluster, min_pct=25.0, min_lift=1.25, top_n=6):
    """Categories that are both common within the cluster and over-represented vs overall."""
    p = profile[(profile["cluster"] == cluster)
                & (profile["pct_in_cluster"] >= min_pct)
                & (profile["lift"] >= min_lift)]
    return p.sort_values(["lift", "pct_in_cluster"], ascending=False).head(top_n)


def wilson_interval(successes, n, z=1.96):
    successes = np.asarray(successes, dtype=float)
    n = np.asarray(n, dtype=float)
    p = np.where(n > 0, successes / np.maximum(n, 1), np.nan)
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return centre - half, centre + half


def cramers_v_from_table(table: pd.DataFrame) -> float:
    from scipy.stats import chi2_contingency
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    r, c = table.shape
    return float(np.sqrt(chi2 / (n * (min(r, c) - 1))))


# ---------------------------------------------------------------------------
# Geographical distribution of profiles (post-clustering only: geography is never a clustering input)
# ---------------------------------------------------------------------------
MADEIRA_DISTRICT_TOKENS = ("Madeira", "Porto Santo")


def normalise_place_name(values) -> pd.Series:
    """Accent-, case- and punctuation-insensitive key for joining place names ('Nazaré' == 'Nazare')."""
    import unicodedata
    s = pd.Series(values, dtype="string")
    s = s.map(lambda v: unicodedata.normalize("NFKD", v).encode("ascii", "ignore").decode()
              if isinstance(v, str) else v)
    return (s.str.upper().str.replace(r"[^A-Z ]", " ", regex=True)
             .str.replace(r"\s+", " ", regex=True).str.strip())


def benjamini_hochberg(p_values) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (false discovery rate)."""
    p = np.asarray(p_values, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = ok.sum()
    if m:
        order = np.argsort(p[ok])
        ranked = p[ok][order] * m / np.arange(1, m + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
        out = np.empty(m); out[order] = ranked
        q[ok] = out
    return q


def area_profile_table(area, labels, profiles, min_n: int = 0, alpha: float = 0.05) -> pd.DataFrame:
    """Long table area x profile for the geographical distribution of the profiles.

    * Denominator of every share: profiled accidents recorded in the area.
    * National share: all profiled accidents (including the few with unknown area).
    * ``pct_of_profile_total``: absolute concentration, the area's share of all accidents of the profile.
    * ``lift`` = share in area / national share; its 95% interval comes from the Wilson interval of the
      share (the national share, estimated from ~490k accidents, is treated as fixed).
    * ``p_value``: two-proportion z-test of the area against the rest of the country; ``q_value`` is
      Benjamini-Hochberg-adjusted over all area x profile cells of the table.
    * ``sufficient``: the area has at least ``min_n`` profiled accidents; other rows should be shown as
      insufficient data rather than interpreted.
    """
    from scipy.stats import norm
    area = pd.Series(area, dtype="string").reset_index(drop=True)
    labels = pd.Series(labels).reset_index(drop=True)
    if len(area) != len(labels):
        raise ValueError("area and labels must be aligned")
    n_total = len(labels)
    national = labels.value_counts().reindex(profiles, fill_value=0)
    known = area.notna()
    counts = pd.crosstab(area[known], labels[known]).reindex(columns=profiles, fill_value=0)
    n_area = counts.sum(axis=1)
    rows = []
    for prof in profiles:
        k = counts[prof].to_numpy(float)
        n = n_area.to_numpy(float)
        p_nat = national[prof] / n_total
        share = k / n
        lo, hi = wilson_interval(k, n)
        k_rest, n_rest = national[prof] - k, n_total - n
        p_pool = national[prof] / n_total
        se = np.sqrt(p_pool * (1 - p_pool) * (1 / n + 1 / np.maximum(n_rest, 1)))
        z = (share - k_rest / np.maximum(n_rest, 1)) / se
        rows.append(pd.DataFrame({
            "area": counts.index, "n_area": n.astype(int), "profile": prof,
            "n_profile_area": k.astype(int),
            "share_pct": 100 * share, "share_ci_low_pct": 100 * lo, "share_ci_high_pct": 100 * hi,
            "national_pct": 100 * p_nat, "diff_pp": 100 * (share - p_nat),
            "lift": share / p_nat, "lift_ci_low": lo / p_nat, "lift_ci_high": hi / p_nat,
            "pct_of_profile_total": 100 * k / national[prof],
            "pct_of_all_accidents": 100 * n / n_total,
            "z": z, "p_value": 2 * norm.sf(np.abs(z)),
        }))
    out = pd.concat(rows, ignore_index=True)
    out["sufficient"] = out["n_area"] >= min_n
    out["q_value"] = np.nan
    out.loc[out["sufficient"], "q_value"] = benjamini_hochberg(out.loc[out["sufficient"], "p_value"])
    out["significant"] = out["q_value"] < alpha
    out["direction"] = np.select(
        [~out["sufficient"], out["significant"] & (out["lift"] > 1), out["significant"] & (out["lift"] < 1)],
        ["insufficient data", "over-represented", "under-represented"], default="not different")
    return out


def composition_dissimilarity(area, labels, profiles) -> pd.DataFrame:
    """Index of dissimilarity between each area's profile mix and the national mix.

    D = 0.5 * sum_k |share_k(area) - share_k(national)|, in percent: the percentage of the area's
    accidents that would have to belong to a different profile for the area to match the national mix.
    """
    area = pd.Series(area, dtype="string").reset_index(drop=True)
    labels = pd.Series(labels).reset_index(drop=True)
    nat = labels.value_counts(normalize=True).reindex(profiles, fill_value=0)
    known = area.notna()
    tab = pd.crosstab(area[known], labels[known]).reindex(columns=profiles, fill_value=0)
    shares = tab.div(tab.sum(axis=1), axis=0)
    out = pd.DataFrame({"n_area": tab.sum(axis=1),
                        "dissimilarity_pct": 50 * (shares - nat).abs().sum(axis=1)})
    out["most_overrepresented"] = (shares / nat).idxmax(axis=1)
    out["max_lift"] = (shares / nat).max(axis=1)
    return out


def profile_geographic_dissimilarity(area, labels, profiles) -> pd.Series:
    """Per profile: 0.5 * sum_a |share of the profile's accidents in a - share of all accidents in a|, %.

    0 means the profile is spread across areas exactly like accidents in general; larger values mean a
    more geographically distinctive profile. Used to choose which profiles to map.
    """
    area = pd.Series(area, dtype="string").reset_index(drop=True)
    labels = pd.Series(labels).reset_index(drop=True)
    known = area.notna()
    tab = pd.crosstab(area[known], labels[known]).reindex(columns=profiles, fill_value=0)
    all_share = tab.sum(axis=1) / tab.to_numpy().sum()
    prof_share = tab / tab.sum(axis=0)
    return 50 * prof_share.sub(all_share, axis=0).abs().sum(axis=0)
