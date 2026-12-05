"""Export parsed game events for the statistical-learning assignment.

Usage:
    python -m engine.assignment [--parsed-dir PATH] [--out PATH]

The CSV has one row per record in the parser's event tables. It contains observed
round labels as context, but no model-generated predictions or action scores.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from engine import paths
from engine.manifest import MANIFEST_NAME


# Player-state samples (`ticks`) and round descriptors (`rounds`) are not discrete
# events. Keep the event-bearing raw tables intact, including utility lifecycles.
EVENT_TABLES = {
    "kills": "tick",
    "damages": "tick",
    "grenades": "throw_tick",
    "smokes": "start_tick",
    "infernos": "start_tick",
    "flashes": "detonate_tick",
    "bomb": "tick",
    "weapon_fire": "tick",
    "footsteps": "tick",
    "items": "tick",
}


def _read_meta(match_dir: Path) -> dict:
    meta_path = match_dir / "meta.parquet"
    if not meta_path.is_file():
        return {}
    frame = pl.read_parquet(meta_path)
    return frame.row(0, named=True) if frame.height else {}


def _event_type(table: str, frame: pl.DataFrame) -> pl.Expr:
    """Produce useful event labels while retaining the source columns unchanged."""
    fixed = {"kills": "kill", "damages": "damage", "smokes": "smoke",
             "infernos": "inferno", "flashes": "flash", "footsteps": "footstep"}
    if table == "grenades" and "type" in frame.columns:
        return pl.concat_str([pl.lit("grenade_"), pl.col("type").cast(pl.String)])
    if table in ("bomb", "items") and "event" in frame.columns:
        return pl.concat_str([pl.lit(table + "_"), pl.col("event").cast(pl.String)])
    return pl.lit(fixed.get(table, table))


def _with_round_context(events: pl.DataFrame, rounds: pl.DataFrame) -> pl.DataFrame:
    """Attach a round number and observed outcome/duration to each event where known."""
    if events.is_empty():
        return events
    round_rows = rounds.to_dicts()
    if not round_rows:
        return events.with_columns(
            pl.lit(None, dtype=pl.Int32).alias("round_num"),
            pl.lit(None, dtype=pl.String).alias("winner_side"),
            pl.lit(None, dtype=pl.Int8).alias("ct_won"),
            pl.lit(None, dtype=pl.Float64).alias("round_duration_s"),
        )

    labels = []
    for row in round_rows:
        end_tick = row.get("official_end_tick") or row.get("end_tick")
        start_tick = row.get("start_tick") or row.get("freeze_end_tick")
        labels.append({
            "_bounds_round_num": row.get("round_num"),
            "_round_start": start_tick,
            "_round_end": end_tick,
            "winner_side": row.get("winner_side"),
        })
    bounds = pl.DataFrame(labels).drop_nulls(["_round_start", "_round_end"]).sort("_round_start")
    if bounds.is_empty():
        matched = events.with_columns(pl.lit(None, dtype=pl.Int32).alias("_matched_round"))
    else:
        matched = (
            events.sort("event_tick")
            .join_asof(bounds, left_on="event_tick", right_on="_round_start", strategy="backward")
            .with_columns(
                pl.when(pl.col("event_tick") <= pl.col("_round_end"))
                .then(pl.col("_bounds_round_num"))
                .otherwise(None)
                .cast(pl.Int32)
                .alias("_matched_round")
            )
        )

    if "round_num" not in matched.columns:
        matched = matched.with_columns(pl.lit(None, dtype=pl.Int32).alias("round_num"))
    if "winner_side" not in matched.columns:
        matched = matched.with_columns(pl.lit(None, dtype=pl.String).alias("winner_side"))
    matched = matched.with_columns(
        pl.coalesce("round_num", "_matched_round").cast(pl.Int32).alias("round_num"),
    )
    matched = matched.drop([c for c in ("_bounds_round_num", "_round_start", "_round_end", "_matched_round")
                            if c in matched.columns])

    lookup = {}
    for row in round_rows:
        winner = row.get("winner_side")
        freeze_end = row.get("freeze_end_tick")
        end_tick = row.get("official_end_tick") or row.get("end_tick")
        lookup[row.get("round_num")] = {
            "winner_side": winner,
            "ct_won": int(winner == "ct") if winner in ("ct", "t") else None,
            "round_duration_s": None,
            "_freeze_end": freeze_end,
            "_end_tick": end_tick,
        }
    tick_rate = events.get_column("_tick_rate")[0] if "_tick_rate" in events.columns else None
    matched = matched.with_columns(
        pl.col("round_num").replace_strict(
            {key: value["winner_side"] for key, value in lookup.items()}, default=None
        ).cast(pl.String).alias("winner_side"),
        pl.col("round_num").replace_strict(
            {key: value["ct_won"] for key, value in lookup.items()}, default=None
        ).cast(pl.Int8).alias("ct_won"),
    )
    duration_map = {}
    for key, value in lookup.items():
        freeze_end, end_tick = value["_freeze_end"], value["_end_tick"]
        duration_map[key] = ((end_tick - freeze_end) / tick_rate
                             if tick_rate and freeze_end is not None and end_tick is not None
                             and end_tick >= freeze_end else None)
    return matched.with_columns(
        pl.col("round_num").replace_strict(duration_map, default=None)
        .cast(pl.Float64).alias("round_duration_s")
    ).drop("_tick_rate")


def _match_events(match_dir: Path) -> pl.DataFrame:
    rounds_path = match_dir / "rounds.parquet"
    if not rounds_path.is_file():
        return pl.DataFrame()
    rounds = pl.read_parquet(rounds_path)
    meta = _read_meta(match_dir)
    tick_rate = meta.get("tick_rate")
    parts = []
    for table, tick_col in EVENT_TABLES.items():
        path = match_dir / f"{table}.parquet"
        if not path.is_file():
            continue
        frame = pl.read_parquet(path)
        if frame.is_empty():
            continue
        parts.append(frame.with_columns(
            pl.lit(match_dir.name).alias("match_key"),
            pl.lit(meta.get("map")).cast(pl.String).alias("map"),
            pl.lit(table).alias("source_table"),
            _event_type(table, frame).alias("event_type"),
            pl.col(tick_col).cast(pl.Int64, strict=False).alias("event_tick"),
            pl.lit(tick_rate).cast(pl.Float64).alias("_tick_rate"),
            *([] if "round_num" in frame.columns else [pl.lit(None, dtype=pl.Int32).alias("round_num")]),
        ))
    if not parts:
        return pl.DataFrame()
    events = pl.concat(parts, how="diagonal_relaxed")
    return _with_round_context(events, rounds)


def export(parsed_dir: Path = paths.PARSED_DIR,
           output: Path = paths.DATA_DIR / "events.csv") -> int:
    """Write one row per parsed event record and return the event count."""
    parsed_dir, output = Path(parsed_dir), Path(output)
    parts = []
    if parsed_dir.is_dir():
        for match_dir in sorted(p for p in parsed_dir.iterdir() if p.is_dir()):
            if (match_dir / MANIFEST_NAME).is_file():
                frame = _match_events(match_dir)
                if not frame.is_empty():
                    parts.append(frame)
    output.parent.mkdir(parents=True, exist_ok=True)
    events = pl.concat(parts, how="diagonal_relaxed") if parts else pl.DataFrame(
        schema={"match_key": pl.String, "map": pl.String, "round_num": pl.Int32,
                "event_tick": pl.Int64, "source_table": pl.String, "event_type": pl.String,
                "winner_side": pl.String, "ct_won": pl.Int8, "round_duration_s": pl.Float64}
    )
    count = events.height
    events.write_csv(output)
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parsed-dir", type=Path, default=paths.PARSED_DIR,
                        help=f"parsed match folder (default: {paths.PARSED_DIR})")
    parser.add_argument("--out", type=Path, default=paths.DATA_DIR / "events.csv",
                        help="output CSV (default: data/events.csv)")
    args = parser.parse_args(argv)
    count = export(args.parsed_dir, args.out)
    print(f"wrote {count} event records to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
