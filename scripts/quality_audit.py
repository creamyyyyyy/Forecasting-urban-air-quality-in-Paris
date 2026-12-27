"""Read-only positional audit of the checksum-verified Zenodo v1 CSV."""

import json
from decimal import Decimal
from pathlib import Path

import pandas as pd


# One-based column numbers refer to the original CSV, including both time fields.
# Gas and particle identities are inferred from the paper's Table 1, not headers.
POLLUTANTS = ["CO", "PM10", "PM2_5", "NO", "NO2"]
PAPER_FEB = [0.32, 27.00, 18.44, 15.76, 33.81]
# (source position, candidate name, unit, component, divisor, missing code)
WEATHER = [
    (3, "wind_direction", "degree", 0, 1, 999),
    (3, "wind_speed", "m/s", 3, 10, 9999),
    (4, "visibility", "m", 0, 1, 999999),
    (5, "temperature", "degC", 0, 10, 9999),
    (6, "dew_point_candidate", "degC if DEW", 0, 10, 9999),
    (7, "sea_level_pressure", "hPa", 0, 10, 99999),
]


def runs(hours):
    """Consecutive printed hour labels, without interpreting a time zone."""
    hours = pd.Series(hours).sort_values()
    for _, group in hours.groupby(hours.diff().ne(pd.Timedelta(hours=1)).cumsum()):
        yield group.iloc[0].isoformat(), group.iloc[-1].isoformat(), len(group)


def save_hourly_data(values, hours, raw, processed, out, fractions):
    """Construct the confirmed wall-label index and split by target hour."""
    values = values.set_axis(pd.DatetimeIndex(hours, name="timestamp")).sort_index()
    if not values.index.is_unique:
        raise ValueError("Conflicting source hours require review before splitting")
    grid = pd.date_range(values.index.min(), values.index.max(), freq="h", name="timestamp")
    if not values.index.isin(grid).all():
        raise ValueError("Off-grid timestamp in hourly source")
    hourly = values.reindex(grid)
    observed = hourly.notna()
    trace = raw[[6, 10]].rename(columns={6: "column_6_raw", 10: "target_raw"})
    trace["csv_row"] = pd.array(raw.index, dtype="Int64")
    hourly = hourly.join(trace.set_axis(hours))
    hourly["y_true"] = hourly["PM2_5"]
    hourly["target_observed"] = observed["PM2_5"]
    ratios = [Decimal(str(f)) for f in fractions]
    if len(ratios) != 3 or min(ratios) <= 0 or sum(ratios) != 1:
        raise ValueError("Expected three positive chronological split fractions summing to one")
    cuts = [0] + [int(len(grid) * sum(ratios[:n])) for n in (1, 2, 3)]
    splits = {}
    for name, left, right in zip(("train", "validation", "test"), cuts, cuts[1:]):
        if left == right:
            raise ValueError("Empty split")
        segment = grid[left:right]
        hourly.loc[segment, "split"] = name
        splits[name] = {"start_index": left, "stop_index_exclusive": right,
                        "first_timestamp": segment[0].isoformat(), "last_timestamp": segment[-1].isoformat(),
                        "hours": len(segment), "valid_targets": int(observed.loc[segment, "PM2_5"].sum())}
    processed.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(processed / "hourly_cleaned.csv", date_format="%Y-%m-%dT%H:%M:%S")
    observed.to_csv(processed / "observed_mask.csv", date_format="%Y-%m-%dT%H:%M:%S")
    split_info = {"basis": "target timestamp, source clock label, timezone unresolved",
                  "indexing": "zero-based, floor cumulative fractions, stop exclusive",
                  "fractions": fractions, "splits": splits}
    (out / "split_indices.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")
    return observed


def audit(path: Path, out: Path, processed: Path, fractions):
    raw = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    raw.columns = range(1, len(raw.columns) + 1)
    raw.index += 1
    hours = pd.to_datetime(raw[2], format="%Y-%m-%dT%H:%M:%S")
    alternate = pd.to_datetime(raw[1], format="%m/%d/%Y %H:%M", errors="coerce")
    labels = pd.DatetimeIndex(hours)
    gaps = pd.date_range(labels.min(), labels.max(), freq="h").difference(labels)
    intervals = []
    stats = []
    anomalies = []
    columns = [(1, "display_time", "M/D/YYYY H:MM", "first cell is a literal"),
               (2, "iso_time", "YYYY-MM-DDTHH:MM:SS", "offset absent")]
    mask = pd.DataFrame({"csv_row": raw.index, "source_time": raw[2]}, index=raw.index)
    cleaned = pd.DataFrame(index=raw.index)

    def flag(positions, col, reason):
        for row in positions:
            anomalies.append((row, raw.at[row, 2], col, raw.at[row, col], reason))

    def measure(name, col, token, divisor, sentinel, unit, evidence):
        numeric = pd.to_numeric(token, errors="coerce")
        invalid = numeric.isna() | numeric.eq(sentinel)
        valid = numeric.mask(invalid) / divisor
        mask[name] = valid.notna()
        cleaned[name] = valid
        flag(raw.index[numeric.isna()], col, name + ":empty_or_nonnumeric")
        flag(raw.index[numeric.eq(sentinel)], col, name + ":sentinel")
        groups = list(runs(hours[invalid]))
        intervals.extend((name, *g) for g in groups)
        stats.append((name, len(raw), int(invalid.sum()), invalid.mean(),
                      max((g[2] for g in groups), default=0), int(numeric.isna().sum()),
                      valid.min(), valid.max()))
        columns.append((col, name, unit, evidence))
        return valid

    flag(raw.index[alternate.isna()], 1, "unparseable_display_time")
    mismatch = alternate.notna() & alternate.ne(hours)
    flag(raw.index[mismatch], 1, "time_fields_disagree")
    # Diagnose what would happen under the timezone claimed in the record.
    nonexistent = labels.tz_localize("Europe/Paris", ambiguous=True, nonexistent="NaT").isna()
    ambiguous = labels.tz_localize("Europe/Paris", ambiguous="NaT", nonexistent="shift_forward").isna()
    flag(raw.index[nonexistent], 2, "nonexistent_if_Europe/Paris")
    flag(raw.index[ambiguous], 2, "ambiguous_if_Europe/Paris")
    for col, name, unit, part, divisor, sentinel in WEATHER:
        if col == 6:
            columns.append((col, "column_6_raw", "unresolved", "archived verbatim; excluded from features"))
            continue
        parts = raw[col].str.split(",")
        measure(name, col, parts.str[part], divisor, sentinel, unit,
                f"ISD candidate; component {part + 1}; divide by {divisor}; sentinel {sentinel}")
    flag(raw.index[raw[7].str.endswith(",2")], 7, "pressure_quality_code_2_review")
    feb = {}
    for col, name in enumerate(POLLUTANTS, start=8):
        values = measure(name, col, raw[col], 1, -999,
                         "unresolved (mg/m³ or µg/m³)" if name == "CO" else "µg/m³",
                         "confirmed mapping from paper Table 1 February means")
        feb[name] = round(float(values[hours.dt.month == 2].mean()), 2)
        if name == "PM2_5":
            mask["target_raw"] = raw[col]
    observed = save_hourly_data(cleaned, hours, raw, processed, out, fractions)
    gap_runs = list(runs(gaps))
    intervals.extend(("absent_hour_label", *g) for g in gap_runs)
    # Keep source-only counts comparable with the pre-confirmation audit.
    # Hourly counts additionally include all absent source rows.
    hourly_stats = {}
    for name in observed:
        missing = ~observed[name]
        groups = list(runs(observed.index[missing]))
        hourly_stats[name] = (len(observed), int(missing.sum()), missing.mean(),
                              max((g[2] for g in groups), default=0))
        intervals.extend(("hourly:" + name, *g) for g in groups)
    stats = [(*entry, *hourly_stats[entry[0]]) for entry in stats]
    for name, rows, fields in [
        ("column_description", columns, ["csv_column", "field", "unit_or_format", "basis"]),
        ("missing_statistics", stats, ["field", "source_rows", "visible_missing", "fraction_of_source_rows",
                                       "longest_consecutive_missing_labels", "empty_or_nonnumeric", "min", "max",
                                       "grid_hours", "missing_on_grid", "fraction_missing_on_grid", "max_run_on_grid"]),
        ("missing_intervals", intervals, ["field", "start_label", "end_label", "hours"]),
        ("abnormal_records", anomalies, ["csv_row", "source_time", "csv_column", "raw_value", "reason"]),
    ]:
        pd.DataFrame(rows, columns=fields).to_csv(out / (name + ".csv"), index=False)
    mask.to_csv(out / "source_observation_mask.csv", index=False)
    summary = {
        "status": "stage_1_complete", "source_manifest": "source_check.json",
        "grid_hours": len(observed), "target_column": 10, "target": "PM2_5", "target_unit": "µg/m³",
        "valid_targets": int(observed["PM2_5"].sum()), "split_manifest": "split_indices.json",
        "duplicate_policy": "fail on duplicate source labels; verified release has none",
        "source_rows": len(raw), "source_columns": len(raw.columns),
        "exact_duplicate_rows": int(raw.duplicated().sum()),
        "timestamp_duplicates": int(labels.duplicated().sum()), "sorted": labels.is_monotonic_increasing,
        "start_label": labels.min().isoformat(), "end_label": labels.max().isoformat(),
        "interval_hours_counts": (hours.diff().dropna() / pd.Timedelta(hours=1)).astype(int).value_counts().to_dict(),
        "missing_hour_labels": len(gaps), "missing_hour_runs": len(gap_runs),
        "max_missing_hour_run": max((g[2] for g in gap_runs), default=0),
        "first_column_unparseable": int(alternate.isna().sum()), "time_disagreements_on_parseable_rows": int(mismatch.sum()),
        "nonexistent_paris_rows": raw.index[nonexistent].tolist(), "ambiguous_paris_rows": raw.index[ambiguous].tolist(),
        "february_means_excluding_sentinel": feb, "paper_table_1_february": dict(zip(POLLUTANTS, PAPER_FEB)),
        "raw_empty_cells": int(raw.eq("").sum().sum()),
        "limitations": ["Diagnostics use printed hour labels; UTC offset and DST unresolved.",
                        "Mask means present in the release after visible sentinel checks; prior imputation unknown.",
                        "Column 6 archived verbatim and excluded from features; CO retained in unresolved source unit.",
                        "Pressure QC=2 flagged and retained; no demonstrated invalid pressure or peak clipping."],
    }
    (out / "data_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
