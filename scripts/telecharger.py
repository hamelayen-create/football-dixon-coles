"""Construit data/matchs.csv à partir de football-data.co.uk.

Ligue 1 (F1) et Premier League (E0), saisons 2015-2016 à 2026-2027 (en cours).
Pour chaque match, on garde le score et les cotes 1N2 :
- Pinnacle, réputé le bookmaker le plus précis : ouverture (PS) et clôture
  (PSC, juste avant le coup d'envoi). Absentes depuis la mi-saison 2025-2026 ;
- moyenne et meilleure cote du marché à la clôture (AvgC, MaxC), quand le site les donne.

    python scripts/telecharger.py
"""

from __future__ import annotations

import csv
import io
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "matchs.csv"
LEAGUES = {"F1": "Ligue 1", "E0": "Premier League"}
SEASONS = [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(2015, 2027)]
URL = "https://football-data.co.uk/mmz4281/{season}/{league}.csv"
FIELDS = ["PSH", "PSD", "PSA", "PSCH", "PSCD", "PSCA",
          "AvgCH", "AvgCD", "AvgCA", "MaxCH", "MaxCD", "MaxCA"]


def fetch(season: str, league: str) -> list[dict]:
    with urllib.request.urlopen(URL.format(season=season, league=league), timeout=60) as r:
        raw = r.read()
    text = raw.decode("utf-8-sig", errors="replace")
    return list(csv.DictReader(io.StringIO(text)))


def parse_date(s: str) -> str:
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            pass
    raise ValueError(s)


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    n = 0
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ligue", "saison", "date", "domicile", "exterieur", "buts_dom", "buts_ext",
                    "pin_1", "pin_n", "pin_2", "pin_clo_1", "pin_clo_n", "pin_clo_2",
                    "moy_clo_1", "moy_clo_n", "moy_clo_2", "max_clo_1", "max_clo_n", "max_clo_2"])
        for league, name in LEAGUES.items():
            for season in SEASONS:
                try:
                    rows = fetch(season, league)
                except OSError as e:
                    print(f"{league} {season} : indisponible ({e})")
                    continue
                for r in rows:
                    if not r.get("HomeTeam") or not r.get("FTHG"):
                        continue  # match pas encore joué ou ligne vide
                    odds = [r.get(k, "") for k in FIELDS]
                    w.writerow([name, f"20{season[:2]}-20{season[2:]}", parse_date(r["Date"]),
                                r["HomeTeam"], r["AwayTeam"], r["FTHG"], r["FTAG"], *odds])
                    n += 1
    print(f"{n} matchs -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
