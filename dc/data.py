"""Chargement de data/matchs.csv (sans pandas)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data" / "matchs.csv"


@dataclass
class League:
    name: str
    teams: list[str]
    season: np.ndarray      # "2019-2020", ...
    day: np.ndarray         # jours depuis le 1er janvier 1970
    home: np.ndarray        # indices d'équipes
    away: np.ndarray
    hg: np.ndarray          # buts
    ag: np.ndarray
    pin_open: np.ndarray    # cotes 1N2 (NaN si absentes)
    pin_close: np.ndarray
    avg_close: np.ndarray
    max_close: np.ndarray

    def __len__(self) -> int:
        return len(self.hg)


def _odds(rows, keys) -> np.ndarray:
    return np.array([[float(r[k]) if r[k] else np.nan for k in keys] for r in rows])


def load(path: Path = DATA) -> dict[str, League]:
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for name in sorted({r["ligue"] for r in rows}):
        rs = sorted((r for r in rows if r["ligue"] == name), key=lambda r: r["date"])
        teams = sorted({r["domicile"] for r in rs} | {r["exterieur"] for r in rs})
        idx = {t: i for i, t in enumerate(teams)}
        out[name] = League(
            name=name,
            teams=teams,
            season=np.array([r["saison"] for r in rs]),
            day=np.array([date.fromisoformat(r["date"]).toordinal() - 719163 for r in rs]),
            home=np.array([idx[r["domicile"]] for r in rs]),
            away=np.array([idx[r["exterieur"]] for r in rs]),
            hg=np.array([int(r["buts_dom"]) for r in rs]),
            ag=np.array([int(r["buts_ext"]) for r in rs]),
            pin_open=_odds(rs, ["pin_1", "pin_n", "pin_2"]),
            pin_close=_odds(rs, ["pin_clo_1", "pin_clo_n", "pin_clo_2"]),
            avg_close=_odds(rs, ["moy_clo_1", "moy_clo_n", "moy_clo_2"]),
            max_close=_odds(rs, ["max_clo_1", "max_clo_n", "max_clo_2"]),
        )
    return out


def outcome(hg: np.ndarray, ag: np.ndarray) -> np.ndarray:
    """0 = victoire domicile, 1 = nul, 2 = victoire extérieur."""
    return np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
