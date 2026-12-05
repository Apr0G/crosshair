"""Continuously collect compact 2.5-second FACEIT CS2 round-state snapshots.

Usage:
    .venv\\Scripts\\python.exe -m engine.faceit_state_collector [--region EU]

Stop by creating ``data/round_states/STOP`` or terminating the recorded process.
Only sampled player states are kept; downloaded demos are removed after processing.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import shutil
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from engine import paths
from engine.cli import _load_dotenv
from engine.ingest import check_match_id
from engine.log import redact_text
from engine.parse.awpy3_parser import _awpy3_module, _basic_meta, _header_dict, _rounds_base
from engine.sources import faceit_api
from engine.faceit_assignment import _eligible_matches


SAMPLE_SECONDS = 2.5
BATCH_SIZE = 5
MATCH_DELAY_SECONDS = 300
MIN_FREE_GB = 3.0
DEMO_DIR = paths.ENGINE_DIR / "demos" / "faceit_state_tmp"
OUT_DIR = paths.DATA_DIR / "round_states"
CSV_PATH = OUT_DIR / "round_states.csv"
STOP_FILE = OUT_DIR / "STOP"
HISTORY_FILE = OUT_DIR / "collector.jsonl"


def _log(message: str) -> None:
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"{stamp} {message}", flush=True)


def _load_processed() -> set[str]:
    processed = {p.stem for p in OUT_DIR.glob("*.parquet")}
    if CSV_PATH.is_file() and CSV_PATH.stat().st_size > 0:
        processed.update(
            pl.scan_csv(CSV_PATH, infer_schema_length=0)
            .select("match_id").unique().collect()
            .get_column("match_id").drop_nulls().to_list()
        )
    # Avoid re-collecting the demo samples already used by the earlier smoke runs.
    prior_smokes = paths.ENGINE_DIR / "demos" / "faceit_smoke_5plus"
    if prior_smokes.is_dir():
        processed.update(p.stem.split("_sample_", 1)[0]
                         for p in prior_smokes.glob("*_sample_*.dem"))
    if HISTORY_FILE.is_file():
        for line in HISTORY_FILE.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                if row.get("status") in ("parsed", "failed"):
                    processed.add(row["match_id"])
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    return processed


def _record(match_id: str, status: str, **details) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    row = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "match_id": match_id, "status": status, **details}
    with HISTORY_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=True) + "\n")


def sample_round_states(demo_path: Path, match_id: str) -> tuple[pl.DataFrame, int]:
    """Decode only one player-state snapshot every 2.5 seconds inside each round."""
    awpy = _awpy3_module()
    demo = awpy.Demo(demo_path)
    meta = _basic_meta(_header_dict(demo))
    tick_rate = meta.get("tick_rate")
    if tick_rate not in (64, 128):
        raise ValueError(f"unsupported or unknown tick rate: {tick_rate}")
    rounds = _rounds_base(demo)
    if rounds.is_empty():
        raise ValueError("demo has no readable rounds")

    step = int(round(tick_rate * SAMPLE_SECONDS))
    records: list[dict] = []
    sample_ticks: list[int] = []
    for row in rounds.to_dicts():
        freeze_end = row.get("freeze_end_tick") or row.get("start_tick")
        round_end = row.get("official_end_tick") or row.get("end_tick")
        round_num = row.get("round_num")
        if freeze_end is None or round_end is None or round_num is None or round_end < freeze_end:
            continue
        sample_index = 0
        tick = int(freeze_end)
        while tick <= int(round_end):
            sample_ticks.append(tick)
            winner = row.get("winner_side")
            records.append({
                "tick": tick,
                "round_num": int(round_num),
                "sample_index": sample_index,
                "round_start_tick": row.get("start_tick"),
                "freeze_end_tick": int(freeze_end),
                "round_end_tick": int(round_end),
                "round_winner_side": winner,
                "round_won_ct": (1 if winner == "ct" else 0 if winner == "t" else None),
                "time_into_round_s": (tick - int(freeze_end)) / tick_rate,
            })
            sample_index += 1
            tick += step
    if not sample_ticks:
        raise ValueError("demo has no round snapshots in the sampled intervals")

    samples = pl.DataFrame(records).with_columns(pl.col("tick").cast(pl.Int64))
    players = demo.snapshots(ticks=sorted(set(sample_ticks)))
    if players.is_empty():
        raise ValueError("AWPy returned no player snapshots at the selected ticks")
    states = (
        players.with_columns(pl.col("tick").cast(pl.Int64))
        .join(samples, on="tick", how="inner")
        .with_columns(
            pl.lit(match_id).alias("match_id"),
            pl.lit(meta.get("map")).cast(pl.String).alias("map"),
            pl.lit(tick_rate).cast(pl.Int16).alias("tick_rate"),
        )
        .sort(["round_num", "tick", "steamid"])
    )
    if states.is_empty():
        raise ValueError("no players matched the sampled round ticks")
    return states, len(set(sample_ticks))


def _write_states(states: pl.DataFrame, match_id: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_DIR / f".{match_id}.tmp.csv"
    try:
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            states.write_csv(fh)
        has_rows = CSV_PATH.is_file() and CSV_PATH.stat().st_size > 0
        with tmp.open("r", encoding="utf-8", newline="") as source:
            header = source.readline()
            with CSV_PATH.open("a", encoding="utf-8", newline="") as dest:
                if not has_rows:
                    dest.write(header)
                shutil.copyfileobj(source, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return CSV_PATH


def _free_gb() -> float:
    return shutil.disk_usage(paths.ROOT).free / (1024 ** 3)


def _sleep_or_stop(seconds: int) -> bool:
    for _ in range(seconds):
        if STOP_FILE.exists():
            return True
        time.sleep(1)
    return STOP_FILE.exists()


def collect(region: str = "EU", max_games: int | None = None) -> int:
    """Collect until stopped; max_games is useful for a bounded manual run."""
    _awpy3_module()
    _load_dotenv(paths.ROOT / ".env")
    if not os.environ.get("FACEIT_API_KEY", "").strip():
        raise RuntimeError("FACEIT_API_KEY is missing from .env")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "collector.pid").write_text(str(os.getpid()), encoding="ascii")
    processed = _load_processed()
    parsed_total = 0
    rng = random.Random()
    _log(f"collector started region={region} interval={SAMPLE_SECONDS}s already_processed={len(processed)}")

    while not STOP_FILE.exists() and (max_games is None or parsed_total < max_games):
        if _free_gb() < MIN_FREE_GB:
            _log(f"stopping for disk safety: free space below {MIN_FREE_GB:g} GB")
            return 2
        try:
            candidates = _eligible_matches(region, rng, BATCH_SIZE * 3)
        except Exception as exc:
            _log(f"discovery error {type(exc).__name__}: {redact_text(str(exc))}")
            if _sleep_or_stop(120):
                break
            continue

        new_candidates = [(mid, url) for mid, url in candidates if mid not in processed]
        if not new_candidates:
            _log("no new eligible matches in this search; retrying in 5 minutes")
            if _sleep_or_stop(300):
                break
            continue

        batch_parsed = 0
        for match_id, url in new_candidates:
            if (STOP_FILE.exists() or batch_parsed >= BATCH_SIZE
                    or (max_games is not None and parsed_total >= max_games)):
                break
            if _free_gb() < MIN_FREE_GB:
                _log(f"stopping for disk safety: free space below {MIN_FREE_GB:g} GB")
                return 2
            check_match_id(match_id)
            demo_path = DEMO_DIR / f"{match_id}.dem"
            processed.add(match_id)
            try:
                if demo_path.exists():
                    demo_path.unlink()
                # The downloader prints a changing progress bar; keep the overnight log compact.
                with redirect_stdout(io.StringIO()):
                    faceit_api.download_demo(url, demo_path)
                states, snapshot_count = sample_round_states(demo_path, match_id)
                dest = _write_states(states, match_id)
                _record(match_id, "parsed", rows=states.height, snapshots=snapshot_count,
                        file=str(dest), tick_rate=states["tick_rate"][0])
                parsed_total += 1
                batch_parsed += 1
                _log(f"parsed {match_id}: {snapshot_count} snapshots, {states.height} player-state rows; saved {dest.name}")
            except Exception as exc:
                msg = redact_text(str(exc))
                _record(match_id, "failed", error_type=type(exc).__name__, error=msg[:300])
                _log(f"skipped {match_id}: {type(exc).__name__}: {msg[:180]}")
            finally:
                if demo_path.exists():
                    demo_path.unlink()
            if _sleep_or_stop(MATCH_DELAY_SECONDS):
                break

        if batch_parsed == 0 and not STOP_FILE.exists():
            _log("no demo parsed from this batch; searching again in 2 minutes")
            if _sleep_or_stop(120):
                break
        elif not STOP_FILE.exists() and (max_games is None or parsed_total < max_games):
            _log(f"batch complete: parsed {batch_parsed}; next random search in 30 seconds")
            if _sleep_or_stop(30):
                break

    _log(f"collector stopped cleanly; parsed_this_run={parsed_total}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default="EU", help="FACEIT ranking region (default: EU)")
    parser.add_argument("--max-games", type=int, default=None,
                        help="stop after this many additional parsed matches (default: until STOP file)")
    args = parser.parse_args(argv)
    if args.max_games is not None and args.max_games < 1:
        parser.error("--max-games must be positive")
    try:
        return collect(args.region, args.max_games)
    except KeyboardInterrupt:
        _log("collector interrupted")
        return 130
    except Exception as exc:
        _log(f"collector stopped: {type(exc).__name__}: {redact_text(str(exc))}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
