"""Effective-temperature/noise-intensity tests for the P2 inertia escape paper.

The manuscript theory writes K* = S / (D * delta^2). Existing dose-response
models mainly test the K term. This script asks whether operational proxies for
noise intensity S modulate the inertia slope in the expected direction.

Design:
- Use project-local derived tables only; no raw data are changed.
- Main proxies are operational and not mechanically identical to the excursion
  outcome: net-load ramps, wind/solar ramps, and VRE share.
- GB 1-s frequency variance is computed as a diagnostic proxy only because it is
  outcome-adjacent.
- Report both an interaction model and a low-vs-high noise split. The expected
  sign is positive for K_z:noise_z: higher noise makes the inertia slope less
  negative, i.e. larger K*.
"""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


BASE = Path(__file__).resolve().parents[1]
DER = BASE / "data_derived"
OUT = BASE / "results" / "effective_temperature"
OUT.mkdir(parents=True, exist_ok=True)


def zscore(s: pd.Series) -> pd.Series:
    s = s.astype(float)
    return (s - s.mean()) / s.std(ddof=1)


def kstar_from_bk(bk: float) -> float:
    return -1.0 / bk if bk < 0 else np.nan


def fit_glm(data: pd.DataFrame, formula: str, exposure: str, cluster: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.glm(
            formula,
            data=data,
            family=sm.families.Poisson(),
            offset=np.log(data[exposure].astype(float)),
        ).fit(cov_type="cluster", cov_kwds={"groups": data[cluster]})


def add_gb_frequency_sigma(gb: pd.DataFrame) -> pd.DataFrame:
    """Compute 30-min GB frequency variance once, then reuse the parquet cache."""
    cache = DER / "gb_frequency_noise_30min.parquet"
    if not cache.exists():
        rows = []
        raw_dir = DER / "gb_raw_1s_frequency"
        for path in sorted(raw_dir.glob("fnew-*.csv")):
            df = pd.read_csv(path, usecols=["dtm", "f"])
            df["start"] = pd.to_datetime(df["dtm"]).dt.floor("30min")
            df["dev"] = df["f"].astype(float) - 50.0
            g = df.groupby("start").agg(
                freq_sigma=("dev", "std"),
                freq_mad=("dev", lambda x: np.median(np.abs(x - np.median(x)))),
                freq_n=("dev", "size"),
            )
            rows.append(g.reset_index())
        pd.concat(rows, ignore_index=True).to_parquet(cache, index=False)

    sig = pd.read_parquet(cache)
    sig["start"] = pd.to_datetime(sig["start"])
    return gb.merge(sig, on="start", how="left")


def prepare_gb() -> pd.DataFrame:
    gb = pd.read_parquet(DER / "periods_with_confounds.parquet").copy()
    gb["start"] = pd.to_datetime(gb["start"])
    gb = gb.sort_values("start")
    gb["day"] = gb["start"].dt.floor("D")
    gb["month"] = gb["start"].dt.month.astype("category")
    gb["netload"] = gb["ND"] - gb["wind"] - gb["solar"]
    for c in ["netload", "wind", "solar"]:
        gb[f"{c}_ramp_abs"] = gb[c].diff().abs()
    gb["vre_share"] = (gb["wind"] + gb["solar"]) / gb["ND"].replace(0, np.nan)
    gb["vre_share_ramp_abs"] = gb["vre_share"].diff().abs()
    gb = add_gb_frequency_sigma(gb)
    return gb


def prepare_nordic() -> pd.DataFrame:
    nd = pd.read_parquet(DER / "entsoe" / "nordic_entsoe_merged.parquet").copy()
    nd = nd.sort_values("hour")
    nd["day"] = pd.to_datetime(nd["hour"]).dt.floor("D")
    nd["month"] = pd.to_datetime(nd["hour"]).dt.month.astype("category")
    nd["nordic_netload"] = nd["nordic_load"] - nd["nordic_wind"] - nd["nordic_solar"]
    for c in ["nordic_netload", "nordic_wind", "nordic_solar", "nordic_vre_share"]:
        nd[f"{c}_ramp_abs"] = nd[c].diff().abs()
    return nd


def analyse_system(
    df: pd.DataFrame,
    system: str,
    thresholds: list[tuple[str, str]],
    exposure: str,
    k_col: str,
    cluster: str,
    base_controls: list[str],
    proxies: list[tuple[str, str, str]],
) -> tuple[list[dict], list[dict]]:
    rows_interaction: list[dict] = []
    rows_split: list[dict] = []

    for thr_label, outcome in thresholds:
        for proxy, label, evidence_role in proxies:
            need = [outcome, exposure, k_col, cluster, proxy] + base_controls
            d = df.dropna(subset=need).copy()
            if len(d) < 500 or d[outcome].sum() < 20:
                continue
            d["y"] = d[outcome].astype(int)
            d["K_z"] = zscore(d[k_col])
            d["noise_z"] = zscore(d[proxy])
            for c in base_controls:
                d[f"{c}_z"] = zscore(d[c])

            control_terms = " + ".join(f"{c}_z" for c in base_controls)
            formula = "y ~ K_z + noise_z + K_z:noise_z"
            if control_terms:
                formula += " + " + control_terms
            formula += " + C(month)"
            try:
                m = fit_glm(d, formula, exposure, cluster)
            except Exception as exc:
                rows_interaction.append(
                    {
                        "system": system,
                        "threshold": thr_label,
                        "proxy": label,
                        "role": evidence_role,
                        "status": f"fit_failed: {type(exc).__name__}",
                    }
                )
                continue

            ksd = d[k_col].std(ddof=1)
            bk = m.params["K_z"] / ksd
            bint = m.params["K_z:noise_z"] / ksd
            zint = m.params["K_z:noise_z"] / m.bse["K_z:noise_z"]
            bnoise = m.params["noise_z"]
            znoise = m.params["noise_z"] / m.bse["noise_z"]
            rows_interaction.append(
                {
                    "system": system,
                    "threshold": thr_label,
                    "proxy": label,
                    "role": evidence_role,
                    "n": int(len(d)),
                    "events": int(d[outcome].sum()),
                    "b_K_at_mean_noise": bk,
                    "Kstar_at_mean_noise": kstar_from_bk(bk),
                    "b_noise": bnoise,
                    "z_noise": znoise,
                    "b_KxNoise_per_inertia_unit": bint,
                    "z_KxNoise": zint,
                    "expected_direction": "positive interaction => higher S weakens K slope / larger Kstar",
                }
            )

            q25, q75 = d[proxy].quantile([0.25, 0.75])
            for band, sub in [("low_Q1", d[d[proxy] <= q25]), ("high_Q4", d[d[proxy] >= q75])]:
                if len(sub) < 300 or sub[outcome].sum() < 10:
                    continue
                form2 = "y ~ K_z"
                if control_terms:
                    form2 += " + " + control_terms
                form2 += " + C(month)"
                try:
                    mm = fit_glm(sub, form2, exposure, cluster)
                    bks = mm.params["K_z"] / ksd
                    zs = mm.params["K_z"] / mm.bse["K_z"]
                    rows_split.append(
                        {
                            "system": system,
                            "threshold": thr_label,
                            "proxy": label,
                            "role": evidence_role,
                            "band": band,
                            "n": int(len(sub)),
                            "events": int(sub[outcome].sum()),
                            "proxy_median": float(sub[proxy].median()),
                            "b_K": bks,
                            "z_K": zs,
                            "Kstar": kstar_from_bk(bks),
                        }
                    )
                except Exception as exc:
                    rows_split.append(
                        {
                            "system": system,
                            "threshold": thr_label,
                            "proxy": label,
                            "role": evidence_role,
                            "band": band,
                            "status": f"fit_failed: {type(exc).__name__}",
                        }
                    )

    return rows_interaction, rows_split


def write_markdown(inter: pd.DataFrame, split: pd.DataFrame) -> None:
    def fmt(x, nd=3):
        if pd.isna(x):
            return ""
        return f"{x:.{nd}f}"

    lines = [
        "# Effective-temperature / noise-intensity test",
        "",
        "Question: if K* = S/(D*delta^2), do operational noise proxies modulate the inertia slope?",
        "Expected sign: a positive K x noise interaction means high noise makes the K slope less negative,",
        "equivalent to a larger K* and weaker inertia leverage at higher effective temperature.",
        "",
        "Frequency-variance rows are labelled diagnostic because that proxy is computed from the same",
        "frequency signal used to count excursions; operational ramp and VRE proxies are the cleaner tests.",
        "",
        "## Interaction models",
        "",
        "| system | threshold | proxy | role | n | events | b_K | K* | b_noise (z) | KxNoise b (z) | read |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in inter.iterrows():
        status = r.get("status", "")
        if isinstance(status, str) and status:
            continue
        zint = r["z_KxNoise"]
        read = "supports S modulation" if (r["b_KxNoise_per_inertia_unit"] > 0 and abs(zint) >= 2) else (
            "directional only" if r["b_KxNoise_per_inertia_unit"] > 0 else "not supporting"
        )
        lines.append(
            "| {system} | {threshold} | {proxy} | {role} | {n} | {events} | {bk} | {ks} | {bn} ({zn}) | {bi} ({zi}) | {read} |".format(
                system=r["system"],
                threshold=r["threshold"],
                proxy=r["proxy"],
                role=r["role"],
                n=int(r["n"]),
                events=int(r["events"]),
                bk=fmt(r["b_K_at_mean_noise"], 5),
                ks=fmt(r["Kstar_at_mean_noise"], 0),
                bn=fmt(r["b_noise"], 3),
                zn=fmt(r["z_noise"], 1),
                bi=fmt(r["b_KxNoise_per_inertia_unit"], 5),
                zi=fmt(zint, 1),
                read=read,
            )
        )

    lines += [
        "",
        "## Low-vs-high noise split",
        "",
        "| system | threshold | proxy | role | band | n | events | proxy median | b_K | z_K | K* |",
        "|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in split.iterrows():
        status = r.get("status", "")
        if isinstance(status, str) and status:
            continue
        lines.append(
            "| {system} | {threshold} | {proxy} | {role} | {band} | {n} | {events} | {pm} | {bk} | {zk} | {ks} |".format(
                system=r["system"],
                threshold=r["threshold"],
                proxy=r["proxy"],
                role=r["role"],
                band=r["band"],
                n=int(r["n"]),
                events=int(r["events"]),
                pm=fmt(r["proxy_median"], 3),
                bk=fmt(r["b_K"], 5),
                zk=fmt(r["z_K"], 1),
                ks=fmt(r["Kstar"], 0),
            )
        )

    lines += [
        "",
        "## Manuscript-level reading",
        "",
        "- The interaction evidence is mixed, so this should not be used as a new headline claim.",
        "- The cleanest positive pattern is in Nordic net-load and VRE-share ramps: the high-noise quartile has a",
        "  weaker K slope and larger K* than the low-noise quartile at both thresholds.",
        "- GB operational proxies do not show the same modulation, and the frequency-sigma diagnostic is outcome-adjacent.",
        "- Safe wording: the operational-noise test is directionally consistent in the Nordic leg and motivates the",
        "  K* = S/(D*delta^2) interpretation, but it remains exploratory and not causal identification.",
    ]
    (OUT / "effective_temperature_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    gb = prepare_gb()
    nordic = prepare_nordic()

    inter_rows: list[dict] = []
    split_rows: list[dict] = []

    rows = analyse_system(
        gb,
        system="GB",
        thresholds=[("0.1 Hz", "up_0.1")],
        exposure="n",
        k_col="K",
        cluster="day",
        base_controls=["ND", "wind", "solar"],
        proxies=[
            ("netload_ramp_abs", "net-load ramp", "operational"),
            ("wind_ramp_abs", "wind ramp", "operational"),
            ("solar_ramp_abs", "solar ramp", "operational"),
            ("vre_share_ramp_abs", "VRE-share ramp", "operational"),
            ("freq_sigma", "frequency sigma", "diagnostic/outcome-adjacent"),
        ],
    )
    inter_rows.extend(rows[0])
    split_rows.extend(rows[1])

    rows = analyse_system(
        nordic,
        system="Nordic",
        thresholds=[("0.05 Hz", "ex_0.05"), ("0.1 Hz", "ex_0.1")],
        exposure="n",
        k_col="K",
        cluster="day",
        base_controls=["nordic_load"],
        proxies=[
            ("nordic_netload_ramp_abs", "net-load ramp", "operational"),
            ("nordic_wind_ramp_abs", "wind ramp", "operational"),
            ("nordic_solar_ramp_abs", "solar ramp", "operational"),
            ("nordic_vre_share", "VRE share", "operational"),
            ("nordic_vre_share_ramp_abs", "VRE-share ramp", "operational"),
        ],
    )
    inter_rows.extend(rows[0])
    split_rows.extend(rows[1])

    inter = pd.DataFrame(inter_rows)
    split = pd.DataFrame(split_rows)
    inter.to_csv(OUT / "effective_temperature_interactions.csv", index=False)
    split.to_csv(OUT / "effective_temperature_split_slopes.csv", index=False)
    write_markdown(inter, split)
    print(f"Wrote {OUT}")
    print((OUT / "effective_temperature_results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
