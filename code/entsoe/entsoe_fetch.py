#!/usr/bin/env python3
"""Fetch ENTSO-E Transparency Platform data for the NatureTriad P2 leg.

The security token is read from a local secrets file or environment variable.
It is never written to logs, metadata, filenames, or output tables.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable


API_BASE = "https://web-api.tp.entsoe.eu/api"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "entsoe"
DEFAULT_START = "2023-01-01"
DEFAULT_END_EXCLUSIVE = "2025-06-01"

AREA_CODES = {
    # Nordic core bidding zones.
    "FI": "10YFI-1--------U",
    "SE1": "10Y1001A1001A44P",
    "SE2": "10Y1001A1001A45N",
    "SE3": "10Y1001A1001A46L",
    "SE4": "10Y1001A1001A47J",
    "NO1": "10YNO-1--------2",
    "NO2": "10YNO-2--------T",
    "NO3": "10YNO-3--------J",
    "NO4": "10YNO-4--------9",
    "NO5": "10Y1001A1001A48H",
    "DK1": "10YDK-1--------W",
    "DK2": "10YDK-2--------M",
    # Baltic neighbors and large continental controls for robustness checks.
    "EE": "10Y1001A1001A39I",
    "LV": "10YLV-1001A00074",
    "LT": "10YLT-1001A0008Q",
    "DE_LU": "10Y1001A1001A82H",
    "FR": "10YFR-RTE------C",
    "NL": "10YNL----------L",
    "BE": "10YBE----------2",
    "PL": "10YPL-AREA-----S",
    "AT": "10YAT-APG------L",
}

AREA_SETS = {
    "nordic": ["FI", "SE1", "SE2", "SE3", "SE4", "NO1", "NO2", "NO3", "NO4", "NO5", "DK1", "DK2"],
    "nordic_baltic": [
        "FI",
        "SE1",
        "SE2",
        "SE3",
        "SE4",
        "NO1",
        "NO2",
        "NO3",
        "NO4",
        "NO5",
        "DK1",
        "DK2",
        "EE",
        "LV",
        "LT",
    ],
    "acceptance_panel": [
        "FI",
        "SE1",
        "SE2",
        "SE3",
        "SE4",
        "NO1",
        "NO2",
        "NO3",
        "NO4",
        "NO5",
        "DK1",
        "DK2",
        "EE",
        "LV",
        "LT",
        "DE_LU",
        "FR",
        "NL",
        "BE",
        "PL",
        "AT",
    ],
}

FLOW_EDGES = [
    ("FI", "SE1"),
    ("SE1", "FI"),
    ("FI", "EE"),
    ("EE", "FI"),
    ("SE1", "SE2"),
    ("SE2", "SE1"),
    ("SE2", "SE3"),
    ("SE3", "SE2"),
    ("SE3", "SE4"),
    ("SE4", "SE3"),
    ("SE3", "DK1"),
    ("DK1", "SE3"),
    ("SE4", "DK2"),
    ("DK2", "SE4"),
    ("SE4", "LT"),
    ("LT", "SE4"),
    ("SE3", "NO1"),
    ("NO1", "SE3"),
    ("SE2", "NO4"),
    ("NO4", "SE2"),
    ("NO1", "NO2"),
    ("NO2", "NO1"),
    ("NO1", "NO5"),
    ("NO5", "NO1"),
    ("NO3", "NO4"),
    ("NO4", "NO3"),
    ("NO3", "NO5"),
    ("NO5", "NO3"),
    ("DK1", "DK2"),
    ("DK2", "DK1"),
    ("DK1", "DE_LU"),
    ("DE_LU", "DK1"),
    ("DK2", "DE_LU"),
    ("DE_LU", "DK2"),
    ("NO2", "DE_LU"),
    ("DE_LU", "NO2"),
    ("NO2", "NL"),
    ("NL", "NO2"),
]


def parse_utc(value: str) -> dt.datetime:
    value = value.strip()
    if len(value) == 10:
        return dt.datetime.fromisoformat(value).replace(tzinfo=dt.timezone.utc)
    normalized = value.replace("Z", "+00:00")
    parsed = dt.datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def fmt_api_ts(value: dt.datetime) -> str:
    return value.astimezone(dt.timezone.utc).strftime("%Y%m%d%H%M")


def fmt_file_ts(value: dt.datetime) -> str:
    return value.astimezone(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def chunk_range(
    start: dt.datetime, end: dt.datetime, chunk_days: int
) -> Iterable[tuple[dt.datetime, dt.datetime]]:
    cursor = start
    delta = dt.timedelta(days=chunk_days)
    while cursor < end:
        nxt = min(cursor + delta, end)
        yield cursor, nxt
        cursor = nxt


def read_token(args: argparse.Namespace) -> str | None:
    if args.token:
        return args.token.strip()
    if args.token_file:
        path = Path(args.token_file)
        if path.exists():
            return path.read_text(encoding="utf-8").strip()
    env_token = os.environ.get("ENTSOE_SECURITY_TOKEN")
    if env_token:
        return env_token.strip()
    default = ROOT / "secrets" / "entsoe_api_token.txt"
    if default.exists():
        return default.read_text(encoding="utf-8").strip()
    return None


def build_url(token: str, params: dict[str, str]) -> str:
    query = {"securityToken": token}
    query.update(params)
    return API_BASE + "?" + urllib.parse.urlencode(query)


def public_params(params: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in params.items() if k != "securityToken"}


def request_xml(url: str, timeout: int, retries: int, retry_pause_s: float) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/xml,text/xml,*/*",
            "User-Agent": "NatureTriad-data-workbench/entsoe-2026-07-06",
        },
        method="GET",
    )
    for attempt in range(1, retries + 2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            reason = ""
            try:
                root = ET.fromstring(detail.encode("utf-8"))
                reason = " | ".join(
                    text.strip()
                    for text in (node.text for node in root.findall(".//{*}Reason/{*}text"))
                    if text and text.strip()
                )
            except ET.ParseError:
                reason = ""
            if exc.code == 401:
                raise RuntimeError("ENTSO-E returned 401 Unauthorized. Check the token.") from exc
            if exc.code in {429, 500, 502, 503, 504} and attempt <= retries + 1:
                sleep_s = retry_pause_s * attempt
                print(f"  transient HTTP {exc.code}; retry {attempt}/{retries + 1} after {sleep_s:.1f}s")
                time.sleep(sleep_s)
                continue
            extra = f" Reason: {reason}" if reason else ""
            raise RuntimeError(f"ENTSO-E HTTP {exc.code}.{extra} Body: {detail[:500]}") from exc
        except (TimeoutError, socket.timeout, urllib.error.URLError) as exc:
            if attempt <= retries + 1:
                sleep_s = retry_pause_s * attempt
                print(
                    f"  transient network error ({type(exc).__name__}); "
                    f"retry {attempt}/{retries + 1} after {sleep_s:.1f}s"
                )
                time.sleep(sleep_s)
                continue
            raise RuntimeError(f"ENTSO-E network timeout after {attempt} attempts") from exc
    raise RuntimeError("Unexpected ENTSO-E retry loop exit")


def text_at(node: ET.Element, path: str) -> str:
    found = node.find(path)
    return (found.text or "").strip() if found is not None else ""


def iso_duration_to_timedelta(value: str) -> dt.timedelta:
    match = re.fullmatch(r"P(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?)?", value)
    if not match:
        raise ValueError(f"Unsupported ENTSO-E resolution: {value}")
    return dt.timedelta(
        days=int(match.group("days") or 0),
        hours=int(match.group("hours") or 0),
        minutes=int(match.group("minutes") or 0),
    )


def parse_xml(
    xml_bytes: bytes,
    dataset: str,
    query_label: str,
    query_params: dict[str, str],
) -> tuple[list[dict[str, str]], dict[str, object]]:
    root = ET.fromstring(xml_bytes)
    reasons = [reason.text.strip() for reason in root.findall(".//{*}Reason/{*}text") if reason.text]
    rows: list[dict[str, str]] = []
    series_count = 0
    for ts in root.findall(".//{*}TimeSeries"):
        series_count += 1
        mkt_psr = ts.find(".//{*}MktPSRType")
        psr_type = text_at(mkt_psr, "./{*}psrType") if mkt_psr is not None else ""
        psr_name = text_at(mkt_psr, "./{*}PowerSystemResources/{*}name") if mkt_psr is not None else ""
        ts_base = {
            "dataset": dataset,
            "query_label": query_label,
            "document_type": query_params.get("documentType", ""),
            "process_type": query_params.get("processType", ""),
            "business_type": text_at(ts, "./{*}businessType"),
            "in_domain": query_params.get("in_Domain", ""),
            "out_domain": query_params.get("out_Domain", ""),
            "out_bidding_zone_domain": query_params.get("outBiddingZone_Domain", ""),
            "quantity_unit": text_at(ts, "./{*}quantity_Measure_Unit.name"),
            "price_unit": text_at(ts, "./{*}price_Measure_Unit.name"),
            "currency_unit": text_at(ts, "./{*}currency_Unit.name"),
            "psr_type": psr_type,
            "psr_name": psr_name,
        }
        for period in ts.findall(".//{*}Period"):
            start_text = text_at(period, "./{*}timeInterval/{*}start")
            end_text = text_at(period, "./{*}timeInterval/{*}end")
            resolution = text_at(period, "./{*}resolution")
            if not start_text or not resolution:
                continue
            period_start = parse_utc(start_text)
            step = iso_duration_to_timedelta(resolution)
            for point in period.findall("./{*}Point"):
                position_text = text_at(point, "./{*}position")
                if not position_text:
                    continue
                position = int(position_text)
                time_utc = period_start + step * (position - 1)
                quantity = text_at(point, "./{*}quantity")
                price = text_at(point, "./{*}price.amount")
                rows.append(
                    {
                        **ts_base,
                        "period_start_utc": start_text,
                        "period_end_utc": end_text,
                        "resolution": resolution,
                        "position": str(position),
                        "time_utc": time_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "quantity": quantity,
                        "price_amount": price,
                    }
                )
    meta = {
        "root_tag": root.tag,
        "series_count": series_count,
        "point_rows": len(rows),
        "reasons": reasons,
    }
    return rows, meta


def query_specs(dataset: str, areas: list[str]) -> list[tuple[str, dict[str, str]]]:
    specs: list[tuple[str, dict[str, str]]] = []
    if dataset == "actual_load":
        for area in areas:
            specs.append(
                (
                    area,
                    {
                        "documentType": "A65",
                        "processType": "A16",
                        "outBiddingZone_Domain": AREA_CODES[area],
                    },
                )
            )
    elif dataset == "generation":
        for area in areas:
            specs.append(
                (
                    area,
                    {
                        "documentType": "A75",
                        "processType": "A16",
                        "in_Domain": AREA_CODES[area],
                    },
                )
            )
    elif dataset == "price":
        for area in areas:
            specs.append(
                (
                    area,
                    {
                        "documentType": "A44",
                        "in_Domain": AREA_CODES[area],
                        "out_Domain": AREA_CODES[area],
                    },
                )
            )
    elif dataset == "flow":
        selected = set(areas)
        for source, target in FLOW_EDGES:
            if source in selected and target in selected:
                specs.append(
                    (
                        f"{source}_to_{target}",
                        {
                            "documentType": "A11",
                            "in_Domain": AREA_CODES[source],
                            "out_Domain": AREA_CODES[target],
                        },
                    )
                )
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return specs


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = [
        "dataset",
        "query_label",
        "document_type",
        "process_type",
        "business_type",
        "in_domain",
        "out_domain",
        "out_bidding_zone_domain",
        "quantity_unit",
        "price_unit",
        "currency_unit",
        "psr_type",
        "psr_name",
        "period_start_utc",
        "period_end_utc",
        "resolution",
        "position",
        "time_utc",
        "quantity",
        "price_amount",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def fetch_dataset(
    dataset: str,
    areas: list[str],
    start: dt.datetime,
    end: dt.datetime,
    out_dir: Path,
    token: str,
    chunk_days: int,
    pause_s: float,
    timeout: int,
    retries: int,
    retry_pause_s: float,
    overwrite: bool,
) -> tuple[Path, Path]:
    raw_dir = out_dir / "raw_xml" / dataset
    raw_dir.mkdir(parents=True, exist_ok=True)
    chunks = list(chunk_range(start, end, chunk_days))
    specs = query_specs(dataset, areas)
    rows: list[dict[str, str]] = []
    manifest: dict[str, object] = {
        "dataset": dataset,
        "start_utc": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end_utc_exclusive": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "areas": areas,
        "area_codes": {area: AREA_CODES[area] for area in areas},
        "chunk_days": chunk_days,
        "queries": [],
    }
    print(f"{dataset}: {len(specs)} query labels x {len(chunks)} chunks")
    for label, base_params in specs:
        label_rows = 0
        for chunk_start, chunk_end in chunks:
            params = {
                **base_params,
                "periodStart": fmt_api_ts(chunk_start),
                "periodEnd": fmt_api_ts(chunk_end),
            }
            raw_name = (
                f"{dataset}_{label}_{fmt_file_ts(chunk_start)}_"
                f"{fmt_file_ts(chunk_end)}.xml"
            )
            raw_path = raw_dir / raw_name
            if raw_path.exists() and not overwrite:
                xml_bytes = raw_path.read_bytes()
            else:
                url = build_url(token, params)
                xml_bytes = request_xml(
                    url,
                    timeout=timeout,
                    retries=retries,
                    retry_pause_s=retry_pause_s,
                )
                raw_path.write_bytes(xml_bytes)
                time.sleep(pause_s)
            parsed, meta = parse_xml(xml_bytes, dataset, label, params)
            rows.extend(parsed)
            label_rows += len(parsed)
            manifest["queries"].append(
                {
                    "label": label,
                    "params": public_params(params),
                    "raw_xml": str(raw_path),
                    "bytes": len(xml_bytes),
                    **meta,
                }
            )
        print(f"  {label}: {label_rows} rows")
    csv_name = f"entsoe_{dataset}_{start.date()}_{(end - dt.timedelta(days=1)).date()}.csv"
    csv_path = out_dir / csv_name
    write_csv(csv_path, rows)
    manifest["row_count"] = len(rows)
    manifest["generated_at_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_path = csv_path.with_suffix(".metadata.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {csv_path} ({len(rows)} rows)")
    return csv_path, manifest_path


def expand_areas(area_set: str, area_args: list[str]) -> list[str]:
    if area_args:
        areas = area_args
    else:
        areas = AREA_SETS[area_set]
    unknown = [area for area in areas if area not in AREA_CODES]
    if unknown:
        raise SystemExit(f"Unknown ENTSO-E area labels: {unknown}")
    return areas


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token", help=argparse.SUPPRESS)
    parser.add_argument("--token-file", default=str(ROOT / "secrets" / "entsoe_api_token.txt"))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end-exclusive", default=DEFAULT_END_EXCLUSIVE)
    parser.add_argument("--chunk-days", type=int, default=180)
    parser.add_argument("--pause-s", type=float, default=0.35)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--retry-pause-s", type=float, default=8.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--area-set",
        choices=sorted(AREA_SETS),
        default="acceptance_panel",
    )
    parser.add_argument("--area", action="append", default=[])
    parser.add_argument(
        "--dataset",
        action="append",
        choices=["actual_load", "generation", "price", "flow"],
        default=[],
        help="Repeat to fetch multiple datasets. Defaults to all four.",
    )
    parser.add_argument("--list-areas", action="store_true")
    args = parser.parse_args()

    if args.list_areas:
        print(json.dumps({"area_codes": AREA_CODES, "area_sets": AREA_SETS}, indent=2))
        return 0

    token = read_token(args)
    if not token:
        raise SystemExit(
            "Missing ENTSO-E token. Put it in ENTSOE_SECURITY_TOKEN or "
            f"{ROOT / 'secrets' / 'entsoe_api_token.txt'}"
        )
    start = parse_utc(args.start)
    end = parse_utc(args.end_exclusive)
    if end <= start:
        raise SystemExit("--end-exclusive must be after --start")
    areas = expand_areas(args.area_set, args.area)
    datasets = args.dataset or ["actual_load", "generation", "price", "flow"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs: list[dict[str, str]] = []
    for dataset in datasets:
        csv_path, meta_path = fetch_dataset(
            dataset=dataset,
            areas=areas,
            start=start,
            end=end,
            out_dir=out_dir,
            token=token,
            chunk_days=args.chunk_days,
            pause_s=args.pause_s,
            timeout=args.timeout,
            retries=args.retries,
            retry_pause_s=args.retry_pause_s,
            overwrite=args.overwrite,
        )
        outputs.append({"dataset": dataset, "csv": str(csv_path), "metadata": str(meta_path)})
    summary_path = out_dir / "entsoe_fetch_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "start_utc": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end_utc_exclusive": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "areas": areas,
                "datasets": datasets,
                "outputs": outputs,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
