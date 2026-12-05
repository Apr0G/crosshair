"""Download and parse one random FACEIT CS2 match for a quick pipeline smoke run.

Usage:
    python -m engine.faceit_assignment [--region EU] [--seed N] [--games N]

Uses FACEIT_API_KEY from the repository .env. The resulting raw Parquet tables and
event-level CSV contain observed match data only; no model is trained or run.
"""
from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path

from engine import paths
from engine.cli import _load_dotenv
from engine.ingest import check_match_id
from engine.parse.awpy3_parser import _awpy3_module
from engine.parse import worker
from engine.sources import faceit_api, scraper
from engine.assignment import export as export_events


GAME = "cs2"
LEVEL_MIN = 5
RANKING_LIMIT = 100


def _random_level_players(region: str, rng: random.Random, want: int = 12) -> list[dict]:
    """Randomly sample from the first public regional ranking page (level 5+)."""
    data = scraper._api_get(
        f"/rankings/games/{GAME}/regions/{region}",
        {"limit": RANKING_LIMIT, "offset": 0},
    )
    result = [item for item in (data.get("items") or [])
              if isinstance(item.get("game_skill_level"), int)
              and item["game_skill_level"] >= LEVEL_MIN
              and isinstance(item.get("player_id"), str)]
    rng.shuffle(result)
    return result[:want]


def _roster_levels(details: dict) -> list[int] | None:
    levels = []
    for team in (details.get("teams") or {}).values():
        for player in (team or {}).get("roster") or []:
            level = (player or {}).get("game_skill_level")
            if isinstance(level, bool) or not isinstance(level, int):
                return None
            levels.append(level)
    return levels if len(levels) == 10 else None


def _eligible_matches(region: str, rng: random.Random, target: int) -> list[tuple[str, str]]:
    players = _random_level_players(region, rng)
    if not players:
        raise RuntimeError("No level 5+ players found in the regional ranking page")

    match_ids: list[str] = []
    seen: set[str] = set()
    for player in players:
        history = scraper._api_get(
            f"/players/{player['player_id']}/history", {"game": GAME, "limit": 20}
        )
        ids = [row.get("match_id") or row.get("id") for row in history.get("items", [])]
        rng.shuffle(ids)
        for match_id in ids:
            if match_id and match_id not in seen:
                seen.add(match_id)
                match_ids.append(match_id)
        time.sleep(0.1)

    rng.shuffle(match_ids)
    candidates: list[tuple[str, str]] = []
    desired_pool = target
    for match_id in match_ids[:80]:
        details = faceit_api.get_match_details(match_id)
        time.sleep(0.1)
        if not details:
            continue
        levels = _roster_levels(details)
        spread = max(levels) - min(levels) if levels else 0
        if levels is None or min(levels) < LEVEL_MIN or spread > 3:
            continue
        urls = faceit_api.demo_urls_from(details)
        if not urls:
            continue
        candidates.append((match_id, rng.choice(urls)))
        if len(candidates) >= desired_pool:
            break
    rng.shuffle(candidates)
    return candidates


def run(region: str = "EU", seed: int | None = None, games: int = 1) -> dict:
    # Fail before spending FACEIT API/download quota when called via the wrong Python.
    _awpy3_module()
    _load_dotenv(paths.ROOT / ".env")
    if not os.environ.get("FACEIT_API_KEY", "").strip():
        raise RuntimeError("FACEIT_API_KEY is missing from .env")
    if not 1 <= games <= 20:
        raise ValueError("games must be between 1 and 20")
    seed = seed if seed is not None else random.SystemRandom().randrange(1, 2**31)
    rng = random.Random(seed)
    target = games
    print(f"FACEIT CS2 {region}: sampling {target} lobbies with all players at level 5+ and at most a 3-level spread (seed {seed})")

    # Find replacements in case a candidate's demo is unavailable or fails parsing.
    candidates = _eligible_matches(region, rng, target * 3)
    if not candidates:
        raise RuntimeError("No recent level 5+ match with at most a three-level lobby spread and a demo was found")

    demo_dir = paths.ENGINE_DIR / "demos" / "faceit_smoke_5plus"
    demo_dir.mkdir(parents=True, exist_ok=True)
    parsed_dir = paths.PARSED_DIR / f"faceit_smoke_{seed}"
    parsed_dir.mkdir(parents=True, exist_ok=True)

    accepted = []
    rejected = []
    for match_id, url in candidates:
        if len(accepted) >= target:
            break
        key = f"{match_id}_sample_{seed}"
        check_match_id(key)
        demo_path = demo_dir / f"{key}.dem"
        if demo_path.exists():
            rejected.append((match_id, "already downloaded"))
            continue
        try:
            faceit_api.download_demo(url, demo_path)
        except PermissionError:
            raise
        except Exception as exc:
            rejected.append((match_id, type(exc).__name__))
            print(f"  download skipped for {match_id}: {type(exc).__name__}")
            continue
        # CS2 FACEIT demos are commonly 64-tick. Keep the engine's normal 128-tick
        # gate intact, but allow both rates for observed-event assignment exports.
        result = worker.parse_one(demo_path, parsed_dir, allowed_tick_rates=(64, 128))
        if result.get("status") == "parsed":
            accepted.append({"match_id": match_id, "demo": demo_path, "result": result})
            print(f"  parsed {len(accepted)}/{target}: {match_id}")
        else:
            reason = result.get("reason") or result.get("error") or result.get("status", "unknown")
            rejected.append((match_id, reason))
            print(f"  parse skipped for {match_id}: {reason}")

    if not accepted:
        raise RuntimeError("The selected match did not parse successfully")

    events_path = paths.DATA_DIR / "events.csv"
    event_rows = export_events(parsed_dir, events_path)
    print(f"wrote {event_rows} event records from {len(accepted)} parsed matches to {events_path}")
    return {"seed": seed, "target": target, "accepted": accepted,
            "rejected": rejected, "events_path": events_path, "event_rows": event_rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default="EU", help="FACEIT ranking region (default: EU)")
    parser.add_argument("--seed", type=int, default=None, help="random seed for reproducibility")
    parser.add_argument("--games", type=int, default=1, help="number of random eligible games (1-20)")
    args = parser.parse_args(argv)
    try:
        run(args.region, args.seed, args.games)
    except Exception as exc:
        print(f"FACEIT assignment sample stopped: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
