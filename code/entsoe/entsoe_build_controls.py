#!/usr/bin/env python3
"""Build analysis-ready hourly controls from ENTSO-E raw CSV exports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENTSOE_DIR = ROOT / "entsoe"
DEFAULT_DERIVED_DIR = DEFAULT_ENTSOE_DIR / "derived"
DEFAULT_START = "2023-01-01"
DEFAULT_END_EXCLUSIVE = "2025-06-01"

PSR_CATEGORY = {
    "B01": "renewable_non_vre_mw",  # Biomass
    "B02": "fossil_mw",  # Fossil Brown coal/Lignite
    "B03": "fossil_mw",  # Fossil Coal-derived gas
    "B04": "fossil_mw",  # Fossil Gas
    "B05": "fossil_mw",  # Fossil Hard coal
    "B06": "fossil_mw",  # Fossil Oil
    "B07": "fossil_mw",  # Fossil Oil shale
    "B08": "fossil_mw",  # Fossil Peat
    "B09": "renewable_non_vre_mw",  # Geothermal
    "B10": "hydro_mw",  # Hydro Pumped Storage
    "B11": "hydro_mw",  # Hydro Run-of-river and poundage
    "B12": "hydro_mw",  # Hydro Water Reservoir
    "B13": "renewable_non_vre_mw",  # Marine
    "B14": "nuclear_mw",
    "B15": "renewable_non_vre_mw",  # Other renewable
    "B16": "solar_mw",
    "B17": "renewable_non_vre_mw",  # Waste
    "B18": "wind_mw",  # Wind Offshore
    "B19": "wind_mw",  # Wind Onshore
    "B20": "other_mw",
    "B21": "link_mw",
    "B22": "link_mw",
    "B23": "other_mw",
    "B24": "other_mw",
}

CONTROL_COLUMNS = [
    "load_mw",
    "day_ahead_price_eur_mwh",
    "total_generation_mw",
    "wind_mw",
    "solar_mw",
    "vre_mw",
    "vre_share",
    "hydro_mw",
    "nuclear_mw",
    "fossil_mw",
    "renewable_non_vre_mw",
    "other_mw",
    "link_mw",
    "interchange_abs_mw",
]


def newest_csv(folder: Path, pattern: str) -> Path:
    matches = sorted(folder.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        raise FileNotFoundError(f"No file matched {folder / pattern}")
    return matches[0]


def hour_col(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce").dt.floor("h")


def read_numeric_series(
    path: Path,
    value_col: str,
    out_col: str,
    chunksize: int,
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        path,
        usecols=["query_label", "time_utc", value_col],
        chunksize=chunksize,
        low_memory=False,
    ):
        chunk[value_col] = pd.to_numeric(chunk[value_col], errors="coerce")
        chunk["hour_utc"] = hour_col(chunk["time_utc"])
        grouped = (
            chunk.dropna(subset=["hour_utc", value_col])
            .groupby(["query_label", "hour_utc"], as_index=False)[value_col]
            .mean()
            .rename(columns={"query_label": "area", value_col: out_col})
        )
        parts.append(grouped)
    data = pd.concat(parts, ignore_index=True)
    return data.groupby(["area", "hour_utc"], as_index=False)[out_col].mean()


def build_generation_controls(path: Path, chunksize: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    controls: list[pd.DataFrame] = []
    summaries: list[pd.DataFrame] = []
    usecols = ["query_label", "time_utc", "quantity", "psr_type", "psr_name"]
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize, low_memory=False):
        chunk["quantity"] = pd.to_numeric(chunk["quantity"], errors="coerce")
        chunk["hour_utc"] = hour_col(chunk["time_utc"])
        chunk["category"] = chunk["psr_type"].map(PSR_CATEGORY).fillna("unknown_mw")
        clean = chunk.dropna(subset=["hour_utc", "quantity"])
        summary = (
            clean.groupby(["query_label", "psr_type", "psr_name"], dropna=False)
            .agg(rows=("quantity", "size"), mean_mw=("quantity", "mean"))
            .reset_index()
        )
        summaries.append(summary)
        grouped = (
            clean.groupby(["query_label", "hour_utc", "category"])["quantity"]
            .sum()
            .unstack(fill_value=0.0)
            .reset_index()
            .rename(columns={"query_label": "area"})
        )
        controls.append(grouped)
    gen = pd.concat(controls, ignore_index=True)
    gen = gen.groupby(["area", "hour_utc"], as_index=False).sum(numeric_only=True)
    for col in [
        "wind_mw",
        "solar_mw",
        "hydro_mw",
        "nuclear_mw",
        "fossil_mw",
        "renewable_non_vre_mw",
        "other_mw",
        "link_mw",
        "unknown_mw",
    ]:
        if col not in gen:
            gen[col] = 0.0
    gen["vre_mw"] = gen["wind_mw"] + gen["solar_mw"]
    fuel_cols = [
        "wind_mw",
        "solar_mw",
        "hydro_mw",
        "nuclear_mw",
        "fossil_mw",
        "renewable_non_vre_mw",
        "other_mw",
        "unknown_mw",
    ]
    gen["total_generation_mw"] = gen[fuel_cols].sum(axis=1)
    gen["vre_share"] = gen["vre_mw"] / gen["total_generation_mw"].where(
        gen["total_generation_mw"] > 0
    )
    summary = pd.concat(summaries, ignore_index=True)
    summary = (
        summary.groupby(["query_label", "psr_type", "psr_name"], dropna=False)
        .agg(rows=("rows", "sum"), mean_mw=("mean_mw", "mean"))
        .reset_index()
        .rename(columns={"query_label": "area"})
        .sort_values(["area", "psr_type", "psr_name"])
    )
    return gen, summary


def build_interchange_controls(path: Path, chunksize: int) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        path,
        usecols=["query_label", "time_utc", "quantity"],
        chunksize=chunksize,
        low_memory=False,
    ):
        chunk["quantity"] = pd.to_numeric(chunk["quantity"], errors="coerce")
        chunk["hour_utc"] = hour_col(chunk["time_utc"])
        clean = chunk.dropna(subset=["hour_utc", "quantity"]).copy()
        edge = clean["query_label"].str.split("_to_", n=1, expand=True)
        clean["source"] = edge[0]
        clean["target"] = edge[1]
        clean["abs_quantity"] = clean["quantity"].abs()
        edge_hour = (
            clean.groupby(["source", "target", "hour_utc"], as_index=False)["abs_quantity"]
            .mean()
        )
        left = edge_hour.rename(columns={"source": "area"})[["area", "hour_utc", "abs_quantity"]]
        right = edge_hour.rename(columns={"target": "area"})[["area", "hour_utc", "abs_quantity"]]
        parts.extend([left, right])
    data = pd.concat(parts, ignore_index=True)
    return (
        data.groupby(["area", "hour_utc"], as_index=False)["abs_quantity"]
        .sum()
        .rename(columns={"abs_quantity": "interchange_abs_mw"})
    )


def merge_controls(tables: list[pd.DataFrame]) -> pd.DataFrame:
    merged = tables[0]
    for table in tables[1:]:
        merged = merged.merge(table, on=["area", "hour_utc"], how="outer")
    for col in CONTROL_COLUMNS:
        if col not in merged:
            merged[col] = pd.NA
    return merged[["area", "hour_utc", *CONTROL_COLUMNS]].sort_values(["area", "hour_utc"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entsoe-dir", default=str(DEFAULT_ENTSOE_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_DERIVED_DIR))
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end-exclusive", default=DEFAULT_END_EXCLUSIVE)
    parser.add_argument("--chunksize", type=int, default=500_000)
    args = parser.parse_args()

    entsoe_dir = Path(args.entsoe_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    load_path = newest_csv(entsoe_dir, "entsoe_actual_load_*.csv")
    generation_path = newest_csv(entsoe_dir, "entsoe_generation_*.csv")
    price_path = newest_csv(entsoe_dir, "entsoe_price_*.csv")
    flow_path = newest_csv(entsoe_dir, "entsoe_flow_*.csv")

    print(f"load: {load_path}")
    load = read_numeric_series(load_path, "quantity", "load_mw", args.chunksize)
    print(f"generation: {generation_path}")
    generation, psr_summary = build_generation_controls(generation_path, args.chunksize)
    print(f"price: {price_path}")
    price = read_numeric_series(price_path, "price_amount", "day_ahead_price_eur_mwh", args.chunksize)
    print(f"flow: {flow_path}")
    interchange = build_interchange_controls(flow_path, args.chunksize)

    controls = merge_controls([load, generation, price, interchange])
    start = pd.Timestamp(args.start, tz="UTC")
    end = pd.Timestamp(args.end_exclusive, tz="UTC")
    controls = controls[(controls["hour_utc"] >= start) & (controls["hour_utc"] < end)].copy()
    controls_path = out_dir / "entsoe_area_hourly_controls_2023-01-01_2025-05-31.csv"
    controls.to_csv(controls_path, index=False)
    psr_path = out_dir / "entsoe_generation_psr_summary_2023-01-01_2025-05-31.csv"
    psr_summary.to_csv(psr_path, index=False)

    manifest = {
        "controls_csv": str(controls_path),
        "psr_summary_csv": str(psr_path),
        "row_count": int(len(controls)),
        "start_utc": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end_utc_exclusive": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "areas": sorted(controls["area"].dropna().unique().tolist()),
        "inputs": {
            "load": str(load_path),
            "generation": str(generation_path),
            "price": str(price_path),
            "flow": str(flow_path),
        },
        "notes": [
            "Hourly values are means within each UTC hour.",
            "vre_mw = wind_mw + solar_mw; vre_share uses total_generation_mw as denominator.",
            "interchange_abs_mw is an incident absolute-flow intensity control, not a signed net import/export claim.",
        ],
    }
    manifest_path = out_dir / "entsoe_area_hourly_controls_2023-01-01_2025-05-31.metadata.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
