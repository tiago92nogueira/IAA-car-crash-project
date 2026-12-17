"""Person-level ANSR tables (drivers/vehicles, passengers, pedestrians).

The annual workbooks contain, next to the accident sheet, one sheet per involved
driver/vehicle, per passenger victim and per pedestrian. This module

1. reads and harmonises those sheets across the 15 years (``load_person_table``);
2. aggregates them to **one row per accident** (``aggregate_drivers``,
   ``aggregate_pedestrians``) so they can be joined to the accident table without
   duplicating accidents.

Leakage rules (documented in ``PERSON_LEAKAGE_EXCLUSIONS``) are applied in the
aggregation step: injury columns are never used, and fields whose values are a
consequence of the injuries (e.g. "not tested for alcohol because of injury or
death") are dropped. The passenger table is **not** used for modelling because it
records almost only victims, so any passenger count or attribute reveals the
number of casualties.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

SUPPORTED_EXTENSIONS = {".xls", ".xlsx", ".xlsb"}
UNDEFINED = "NÃO DEFINIDO"


# ---------------------------------------------------------------------------
# Reading and harmonising
# ---------------------------------------------------------------------------

def normalize_label(value) -> str:
    """Lower-case ASCII label without accents, spaces or punctuation."""
    value = unicodedata.normalize("NFKD", str(value))
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]", "", value.lower())


def identify_dataset(sheet_name: str) -> str:
    """Same sheet-classification rule as Notebooks 00 and 01."""
    name = normalize_label(sheet_name)
    if "peao" in name or "peoes" in name:
        return "Pedestrians"
    if "passag" in name or "psg" in name:
        return "Passengers"
    if "cond" in name:
        return "Drivers"
    if "acident" in name or "30diasacv" in name:
        return "Accidents"
    return "Unknown"


def normalize_accident_id(value):
    """Identical to the accident-table rule in Notebook 01 (IDs as plain strings)."""
    if pd.isna(value):
        return None
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and np.isfinite(value) and float(value).is_integer():
        return str(int(value))
    value = str(value).strip()
    if not value:
        return None
    if re.fullmatch(r"\d+\.0", value):
        value = value[:-2]
    return value


# Age-group columns: normalised label suffix -> (label, representative age in years).
AGE_GROUPS = {
    "5": ("<=5", 3.0), "69": ("6-9", 7.5), "1014": ("10-14", 12.0), "1517": ("15-17", 16.0),
    "1820": ("18-20", 19.0), "2124": ("21-24", 22.5), "2529": ("25-29", 27.0),
    "3034": ("30-34", 32.0), "3539": ("35-39", 37.0), "4044": ("40-44", 42.0),
    "4549": ("45-49", 47.0), "5054": ("50-54", 52.0), "5559": ("55-59", 57.0),
    "6064": ("60-64", 62.0), "6569": ("65-69", 67.0), "7074": ("70-74", 72.0),
    "75": (">=75", 80.0), "naodef": (None, np.nan),
}
AGE_ORDER = [label for label, _ in AGE_GROUPS.values() if label]
AGE_MIDPOINT = {label: age for label, age in AGE_GROUPS.values() if label}

COMMON_COLUMNS = {
    "idacidente": "accident_id", "datahora": "datetime", "distrito": "district",
    "concelho": "county", "freguesia": "parish", "entidadesfiscalizadoras": "entity",
    "sexo": "sex", "lesoesa30dias": "injury_30d", "idveiculo": "vehicle_id",
}
DRIVER_COLUMNS = {
    "licencaconducao": "licence", "testealcool": "alcohol_test",
    "accoescondutores": "driver_action", "infcompaaccoesemanobras": "infraction",
    "nomeoutrosfactores": "other_factors", "tempoconducaocontinuada": "driving_time",
    "acessorioscondutores": "safety_equipment", "categoriaveiculos": "vehicle_category",
    "tipoveiculo": "vehicle_type", "tiposervico": "service_type",
    "veiculoespecial": "special_vehicle", "anomatricula": "registration_year",
    "inspeccaoperiodica": "inspection", "certificadoadr": "adr_certificate",
    "cargalotacao": "load", "pneus": "tyres", "seguros": "insurance", "reboque": "trailer",
}
PASSENGER_COLUMNS = {
    "idpassageiro": "passenger_id", "posicaoveiculo": "seat_position",
    "acessoriospassageiro": "safety_equipment",
}
PEDESTRIAN_COLUMNS = {
    "idpeao": "pedestrian_id", "accoespeao": "pedestrian_action",
    "tiponatureza": "nature_type", "natureza": "nature", "tipopeao": "pedestrian_type",
    "materialreflector": "reflective_material",
}
TABLE_COLUMNS = {
    "Drivers": {**COMMON_COLUMNS, **DRIVER_COLUMNS},
    "Passengers": {**COMMON_COLUMNS, **PASSENGER_COLUMNS},
    "Pedestrians": {**COMMON_COLUMNS, **PEDESTRIAN_COLUMNS},
}
AGE_PREFIX = {"Drivers": "condutorgretario", "Passengers": "passageirogretario",
              "Pedestrians": "peaogretario"}


def _read_sheet(file_path: Path, sheet: str) -> pd.DataFrame:
    raw = pd.read_excel(file_path, sheet_name=sheet, engine="calamine", header=None)
    header_row = None
    for idx in range(min(25, len(raw))):
        if any(normalize_label(v) in {"idacidente", "accidentid"} for v in raw.iloc[idx].tolist()):
            header_row = idx
            break
    if header_row is None:
        raise ValueError(f"{file_path.name}/{sheet}: header row with 'Id. Acidente' not found")
    labels = [normalize_label(v) if pd.notna(v) else "" for v in raw.iloc[header_row].tolist()]
    data = raw.iloc[header_row + 1:].reset_index(drop=True)
    data.columns = [f"__blank{i}" if not lab else lab for i, lab in enumerate(labels)]
    data = data[[c for c in data.columns if not c.startswith("__blank")]]
    # 2010-2020 and 2023-2024 label age groups "... (x-y) sum"; 2021-2022 omit "sum".
    data.columns = [c[:-3] if c.endswith("sum") else c for c in data.columns]
    return data.dropna(how="all").reset_index(drop=True)


def _age_group(frame: pd.DataFrame, prefix: str) -> pd.Series:
    """Decode the one-hot age-group columns into one label per person.

    Rows with no group flagged are labelled 60-64 only when that column is absent
    from the sheet (driver sheets of 2010-2022 have no 60-64 column; every other
    row of those sheets has exactly one flag). Rows with several flags or only
    the "not defined" flag are left missing.
    """
    present = {suffix: f"{prefix}{suffix}" for suffix in AGE_GROUPS if f"{prefix}{suffix}" in frame}
    flags = frame[list(present.values())].apply(pd.to_numeric, errors="coerce").fillna(0).gt(0)
    n_flags = flags.sum(axis=1)
    labels = pd.Series(pd.NA, index=frame.index, dtype="string")
    for suffix, column in present.items():
        label = AGE_GROUPS[suffix][0]
        if label:
            labels = labels.mask(flags[column] & n_flags.eq(1), label)
    if "6064" not in present:
        labels = labels.mask(n_flags.eq(0), "60-64")
    return labels


def unify_label_variants(series: pd.Series) -> pd.Series:
    """Merge labels differing only by case/accents/punctuation (keep most frequent spelling)."""
    text = series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    text = text.replace("", pd.NA)
    counts = text.dropna().value_counts()
    preferred = {}
    for label in counts.index:
        preferred.setdefault(normalize_label(label), label)
    return text.map(lambda v: preferred.get(normalize_label(v)) if pd.notna(v) else pd.NA).astype("string")


def load_person_table(raw_dir: Path, table: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read one person-level table for every year and harmonise it.

    Returns the harmonised table (one row per person) and a per-sheet load report.
    """
    if table not in TABLE_COLUMNS:
        raise ValueError(f"table must be one of {sorted(TABLE_COLUMNS)}")
    mapping, prefix = TABLE_COLUMNS[table], AGE_PREFIX[table]
    frames, report = [], []
    files = sorted(f for f in Path(raw_dir).iterdir()
                   if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS)
    for file_path in files:
        year = int(re.search(r"(20\d{2})", file_path.stem).group(1))
        with pd.ExcelFile(file_path, engine="calamine") as workbook:
            sheets = [s for s in workbook.sheet_names if identify_dataset(s) == table]
        for sheet in sheets:
            raw = _read_sheet(file_path, sheet)
            frame = pd.DataFrame({canon: raw[src] for src, canon in mapping.items() if src in raw})
            frame["age_group"] = _age_group(raw, prefix)
            frame.insert(0, "source_year", year)
            unmapped = [c for c in raw.columns if c not in mapping and not c.startswith(prefix)]
            report.append({"year": year, "file": file_path.name, "sheet": sheet, "rows": len(frame),
                           "columns_mapped": len(frame.columns) - 2, "unmapped_columns": ", ".join(unmapped)})
            frames.append(frame)
    people = pd.concat(frames, ignore_index=True)
    people["accident_id"] = people["accident_id"].map(normalize_accident_id).astype("string")
    for column in people.columns:
        if column in {"accident_id", "source_year", "age_group", "datetime", "registration_year"}:
            continue
        people[column] = unify_label_variants(people[column]).astype("category")
    if "registration_year" in people:
        people["registration_year"] = pd.to_numeric(people["registration_year"], errors="coerce")
    people["age_group"] = pd.Categorical(people["age_group"], categories=AGE_ORDER, ordered=True)
    people["age_years"] = people["age_group"].astype("string").map(AGE_MIDPOINT).astype(float)
    return people, pd.DataFrame(report)


# ---------------------------------------------------------------------------
# Accident-level aggregation (modelling features)
# ---------------------------------------------------------------------------

PERSON_LEAKAGE_EXCLUSIONS = {
    "injury_30d (all tables)": "Direct outcome: the 30-day injury of each person defines the target.",
    "alcohol_test": "Values such as 'not tested because of injury or death' and 'tested by (hospital) "
                    "examination' are consequences of the injuries (39% / 29% serious injuries).",
    "other_factors": "'Psychotropic examination' and 'drug screening' are performed mainly on killed or "
                     "hospitalised drivers (43% seriously injured); the field is also absent in 2023-2024.",
    "driving_time": "Mostly 'ignored' or 'not defined'; a reporting artefact with no stable meaning.",
    "Passenger table": "Records almost only victims (323 of 148,409 uninjured), so any passenger count "
                       "or attribute reveals additional casualties.",
    "Pedestrian counts": "Pedestrian rows are almost only victims (124 of 78,859 uninjured); counts would "
                         "reveal the number of casualties. Only pedestrian age and action are used.",
    "vehicle_id, trailer, adr_certificate": "Only recorded in some years or almost always 'not defined'.",
}

VEHICLE_GROUPS = {
    "Automóvel ligeiro": "car",
    "Automóvel pesado": "heavy",
    "Motociclo cilindrada <= 125cc": "motorcycle", "Motociclo cilindrada > 125cc": "motorcycle",
    "Motociclos": "motorcycle",
    "Ciclomotor": "moped",
    "Velocípede": "cycle", "Velocípede com motor": "cycle",
    "Veículo agrícola": "agricultural", "Máquina industrial": "agricultural",
}
VEHICLE_GROUP_ORDER = ["car", "heavy", "motorcycle", "moped", "cycle", "agricultural", "other"]


def _flag(series: pd.Series, pattern: str) -> pd.Series:
    """1.0 where the (accent-insensitive) label matches the regex, NaN if the label is missing/undefined."""
    labels = series.astype("string")
    norm = labels.map(lambda v: normalize_label(v) if pd.notna(v) else pd.NA)
    hit = norm.str.contains(pattern, regex=True, na=False).astype(float)
    undefined = labels.isna() | norm.eq(normalize_label(UNDEFINED))
    return hit.mask(undefined)


def driver_level_flags(drivers: pd.DataFrame) -> pd.DataFrame:
    """Per-driver binary indicators used for the accident-level aggregation."""
    d = pd.DataFrame({"accident_id": drivers["accident_id"]})
    group = drivers["vehicle_category"].astype("string").map(VEHICLE_GROUPS).fillna("other")
    for name in VEHICLE_GROUP_ORDER:
        d[f"veh_{name}"] = group.eq(name).astype(float)
    d["unprotected"] = _flag(drivers["safety_equipment"], r"^semuso")
    d["unlicensed"] = _flag(drivers["licence"], r"^semlicenca|naoadequada|caducada")
    d["uninsured"] = _flag(drivers["insurance"], r"^semseguro")
    d["inspection_invalid"] = _flag(drivers["inspection"], r"^semvalidade")
    d["tyre_defect"] = _flag(drivers["tyres"], r"^comdeficiencia")
    d["load_problem"] = _flag(drivers["load"], r"excesso|excedida|malacondicionada")
    d["public_service"] = _flag(drivers["service_type"], r"^publico")
    special = drivers["special_vehicle"].astype("string")
    d["special_vehicle"] = (special.notna() & special.ne(UNDEFINED)).astype(float)
    d["goods_vehicle"] = _flag(drivers["vehicle_type"], r"mercadorias")
    d["male"] = _flag(drivers["sex"], r"^masculino")
    act = drivers["driver_action"]
    d["act_overtaking"] = _flag(act, r"ultrapassagem")
    d["act_turning_left"] = _flag(act, r"direccaoparaaesquerda|direcaoparaaesquerda")
    d["act_parked"] = _flag(act, r"paradoouestacionado")
    d["act_reversing"] = _flag(act, r"marchaatras")
    d["act_crossing"] = _flag(act, r"atravessando")
    d["act_sudden"] = _flag(act, r"desviobrusco|travagembrusca")
    d["act_starting"] = _flag(act, r"iniciodemarcha|saidadeparqueamento")
    inf = drivers["infraction"]
    d["inf_identified"] = _flag(inf, r"^(?!naoidentificada).+")
    d["inf_speeding"] = _flag(inf, r"velocidadeexcessiva")
    d["inf_signal_disregard"] = _flag(inf, r"desrespeitodasinalizacao|desrespeitodasmarcas")
    d["inf_unsafe_distance"] = _flag(inf, r"distanciasdeseguranca")
    d["inf_irregular_manoeuvre"] = _flag(inf, r"manobrairregular|naosinalizacao")
    d["inf_mechanical"] = _flag(inf, r"falhamecanica|rebentamento")
    d["inf_dazzle"] = _flag(inf, r"encandeamento")
    age = drivers["age_years"]
    d["driver_age"] = age
    d["driver_under25"] = (age < 25).astype(float).where(age.notna())
    d["driver_75plus"] = (age >= 75).astype(float).where(age.notna())
    vehicle_age = drivers["source_year"] - drivers["registration_year"]
    d["vehicle_age"] = vehicle_age.where(vehicle_age.between(0, 60))
    return d


def aggregate_drivers(drivers: pd.DataFrame) -> pd.DataFrame:
    """One row per accident: vehicle mix, driver attributes and recorded manoeuvres.

    Counts are numbers of vehicles; ``any_*`` flags are 1 if at least one driver
    has the attribute (missing labels are ignored, NaN only if all are missing).
    """
    d = driver_level_flags(drivers)
    g = d.groupby("accident_id", sort=False, observed=True)
    out = pd.DataFrame({"n_vehicles": g.size()})
    for name in VEHICLE_GROUP_ORDER:
        out[f"n_{name}"] = g[f"veh_{name}"].sum()
    out["single_vehicle"] = (out["n_vehicles"] == 1).astype(float)
    flag_columns = [c for c in d.columns if c not in {"accident_id", "driver_age", "vehicle_age", "male"}
                    and not c.startswith("veh_")]
    any_flags = g[flag_columns].max()
    any_flags.columns = [f"any_{c}" for c in flag_columns]
    out = out.join(any_flags)
    out["share_male_drivers"] = g["male"].mean()
    out["driver_age_min"] = g["driver_age"].min()
    out["driver_age_max"] = g["driver_age"].max()
    out["vehicle_age_max"] = g["vehicle_age"].max()
    out["has_driver_record"] = 1.0
    return out.reset_index()


def aggregate_pedestrians(pedestrians: pd.DataFrame) -> pd.DataFrame:
    """One row per accident with pedestrians: age and recorded action (no counts, no injuries)."""
    p = pd.DataFrame({"accident_id": pedestrians["accident_id"]})
    age = pedestrians["age_years"]
    p["ped_child"] = (age < 15).astype(float).where(age.notna())
    p["ped_65plus"] = (age >= 65).astype(float).where(age.notna())
    p["ped_75plus"] = (age >= 75).astype(float).where(age.notna())
    p["ped_age"] = age
    act = pedestrians["pedestrian_action"]
    p["ped_on_crossing"] = _flag(act, r"^atravessandoempassagemsinalizada")
    p["ped_crossing_elsewhere"] = _flag(act, r"foradapassagem")
    p["ped_in_carriageway"] = _flag(act, r"plenafaixa|surgindo|transitandopela(direita|esquerda)")
    p["ped_on_kerb"] = _flag(act, r"bermaoupasseio|ilheu")
    g = p.groupby("accident_id", sort=False, observed=True)
    out = g[[c for c in p.columns if c not in {"accident_id", "ped_age"}]].max()
    out.columns = [f"any_{c}" for c in out.columns]
    out["ped_age_max"] = g["ped_age"].max()
    out["ped_age_min"] = g["ped_age"].min()
    return out.reset_index()


def person_features_for_accidents(accident_ids: pd.Series, drivers: pd.DataFrame,
                                  pedestrians: pd.DataFrame) -> pd.DataFrame:
    """Accident-level person features aligned with ``accident_ids`` (same order, same length).

    Accidents without a driver record keep NaN driver features and
    ``has_driver_record = 0``. Accidents without pedestrian rows get 0 in the
    pedestrian flags (no pedestrian recorded) and NaN pedestrian ages.
    """
    ids = pd.DataFrame({"accident_id": accident_ids.astype("string").to_numpy()})
    drv = aggregate_drivers(drivers)
    ped = aggregate_pedestrians(pedestrians)
    out = ids.merge(drv, on="accident_id", how="left", validate="one_to_one")
    out = out.merge(ped, on="accident_id", how="left", validate="one_to_one")
    out["has_driver_record"] = out["has_driver_record"].fillna(0.0)
    ped_flags = [c for c in ped.columns if c.startswith("any_ped_")]
    out[ped_flags] = out[ped_flags].fillna(0.0)
    assert len(out) == len(ids), "aggregation must not duplicate accidents"
    assert (out["accident_id"].to_numpy() == ids["accident_id"].to_numpy()).all(), "row order changed"
    out["accident_id"] = out["accident_id"].astype("string")
    return out


PERSON_FEATURE_GROUPS = {
    "vehicle mix": ["n_vehicles", "n_car", "n_heavy", "n_motorcycle", "n_moped", "n_cycle",
                    "n_agricultural", "n_other", "single_vehicle", "any_goods_vehicle",
                    "any_public_service", "any_special_vehicle", "vehicle_age_max"],
    "driver": ["driver_age_min", "driver_age_max", "any_driver_under25", "any_driver_75plus",
               "share_male_drivers", "any_unprotected", "any_unlicensed", "any_uninsured",
               "any_inspection_invalid", "any_tyre_defect", "any_load_problem"],
    "manoeuvre and infraction": ["any_act_overtaking", "any_act_turning_left", "any_act_parked",
                                 "any_act_reversing", "any_act_crossing", "any_act_sudden",
                                 "any_act_starting", "any_inf_identified", "any_inf_speeding",
                                 "any_inf_signal_disregard", "any_inf_unsafe_distance",
                                 "any_inf_irregular_manoeuvre", "any_inf_mechanical", "any_inf_dazzle"],
    "pedestrian": ["any_ped_child", "any_ped_65plus", "any_ped_75plus", "ped_age_max", "ped_age_min",
                   "any_ped_on_crossing", "any_ped_crossing_elsewhere", "any_ped_in_carriageway",
                   "any_ped_on_kerb"],
    "record": ["has_driver_record"],
}
PERSON_FEATURES = [f for group in PERSON_FEATURE_GROUPS.values() for f in group]
