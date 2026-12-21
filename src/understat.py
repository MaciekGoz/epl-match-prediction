"""Scraper drużynowych statystyk meczowych z Understat (xG, npxG, xPts, PPDA, Deep).

Understat nie udostępnia oficjalnego API. Strona ładuje dane ligi przez wewnętrzne
zapytanie /getLeagueData/<liga>/<sezon>, które zwraca JSON z trzema częściami:
  dates   - lista meczów (drużyny, data, gole, xG),
  teams   - historia meczów każdej drużyny (npxG, xPts, PPDA, deep),
  players - statystyki sezonowe zawodników (tu nieużywane).
"""
import json
import time
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://understat.com"
LEAGUE = "EPL"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "understat"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "X-Requested-With": "XMLHttpRequest",  # bez tego nagłówka serwer nie zwraca JSON
}

# nazwy z Understat -> nazwy z Football-Data

TEAM_MAP = {
    "AFC Bournemouth": "Bournemouth",
    "Brighton & Hove Albion": "Brighton",
    "Cardiff City": "Cardiff",
    "Huddersfield Town": "Huddersfield",
    "Hull City": "Hull",
    "Ipswich Town": "Ipswich",
    "Leeds United": "Leeds",
    "Leicester City": "Leicester",
    "Luton Town": "Luton",
    "Manchester City": "Man City",
    "Manchester United": "Man United",
    "Newcastle United": "Newcastle",
    "Norwich City": "Norwich",
    "Nottingham Forest": "Nott'm Forest",
    "Queens Park Rangers": "QPR",
    "Stoke City": "Stoke",
    "Swansea City": "Swansea",
    "Tottenham Hotspur": "Tottenham",
    "West Bromwich Albion": "West Brom",
    "West Ham United": "West Ham",
    "Wolverhampton Wanderers": "Wolves",
}


#POBIERANIE

def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(HEADERS)
    session.get(BASE_URL, timeout=30)  # pierwsze wejście na stronę ustawia ciasteczka
    return session


def download_season(start_year: int, session=None, raw_dir=RAW_DIR,
                    overwrite=False, delay=2.0) -> Path:
    # pobiera jeden sezon (np. 2014 = 2014/15) i zapisuje surowy JSON
    path = Path(raw_dir) / f"{LEAGUE}_{start_year}.json"
    if path.exists() and not overwrite:
        return path

    session = session or make_session()
    response = session.get(f"{BASE_URL}/getLeagueData/{LEAGUE}/{start_year}", timeout=30)
    response.raise_for_status()
    data = response.json()  # błąd tutaj = serwer zwrócił stronę HTML zamiast danych

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    time.sleep(delay)  # przerwa między zapytaniami, żeby nie obciążać serwera
    return path


def download_all(start_years, raw_dir=RAW_DIR, overwrite=False) -> list[Path]:
    session = None
    paths = []
    for year in start_years:
        path = Path(raw_dir) / f"{LEAGUE}_{year}.json"
        if path.exists() and not overwrite:
            paths.append(path)
            continue
        session = session or make_session()  # sesja tylko wtedy, gdy coś pobieramy
        paths.append(download_season(year, session, raw_dir, overwrite))
        print(f"Pobrano sezon {year}/{str(year + 1)[-2:]}")
    return paths


#PARSOWANIE

def _is_true(value) -> bool:
    return str(value).lower() in ("true", "1")


def parse_season(data: dict, start_year: int) -> pd.DataFrame:
    # 1) statystyki drużyn z części "teams", klucz: (drużyna, data meczu)
    team_stats = {}
    for team in data["teams"].values():
        for m in team["history"]:
            ppda = m["ppda"]
            team_stats[(team["title"], m["date"])] = {
                "npxG": float(m["npxG"]),
                "xPts": float(m["xpts"]),
                "PPDA": float(ppda["att"]) / float(ppda["def"]) if float(ppda["def"]) else float("nan"),
                "Deep": int(m["deep"]),
            }

    # 2) jeden wiersz na rozegrany mecz z części "dates"
    rows = []
    for m in data["dates"]:
        if not _is_true(m["isResult"]):  # pomijamy mecze jeszcze nierozegrane
            continue
        home, away = m["h"]["title"], m["a"]["title"]
        hs = team_stats[(home, m["datetime"])]
        aw = team_stats[(away, m["datetime"])]
        rows.append({
            "Season": f"{start_year}/{str(start_year + 1)[-2:]}",
            "HomeTeam": home,
            "AwayTeam": away,
            "US_Date": m["datetime"],
            "US_FTHG": int(m["goals"]["h"]),
            "US_FTAG": int(m["goals"]["a"]),
            "xG_H": float(m["xG"]["h"]),
            "xG_A": float(m["xG"]["a"]),
            **{f"{k}_H": v for k, v in hs.items()},
            **{f"{k}_A": v for k, v in aw.items()},
        })
    return pd.DataFrame(rows)


def load_xg(start_years, raw_dir=RAW_DIR) -> pd.DataFrame:
    frames = []
    for year in start_years:
        path = Path(raw_dir) / f"{LEAGUE}_{year}.json"
        if not path.exists():
            raise FileNotFoundError(f"Brak pliku: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        frames.append(parse_season(data, year))

    xg = pd.concat(frames, ignore_index=True)
    xg["HomeTeam"] = xg["HomeTeam"].replace(TEAM_MAP)
    xg["AwayTeam"] = xg["AwayTeam"].replace(TEAM_MAP)
    xg["US_Date"] = pd.to_datetime(xg["US_Date"])
    return xg


#Laczenie z Football-Data

def missing_teams(matches: pd.DataFrame, xg: pd.DataFrame) -> set:
    # nazwy z Football-Data, których nie ma w Understat po mapowaniu
    fd = set(matches["HomeTeam"]) | set(matches["AwayTeam"])
    us = set(xg["HomeTeam"]) | set(xg["AwayTeam"])
    return fd - us


def merge_xg(matches: pd.DataFrame, xg: pd.DataFrame) -> pd.DataFrame:
    # para (gospodarz, gość) gra u siebie w sezonie dokładnie raz,
    # więc łączymy po sezonie i drużynach, a nie po dacie
    out = matches.merge(xg, on=["Season", "HomeTeam", "AwayTeam"],
                        how="left", validate="one_to_one")

    n_missing = out["xG_H"].isna().sum()
    has_xg = out["xG_H"].notna()
    goals_differ = has_xg & ((out["FTHG"] != out["US_FTHG"]) | (out["FTAG"] != out["US_FTAG"]))
    days_apart = (out["Date"] - out["US_Date"].dt.normalize()).dt.days.abs()

    print(f"Mecze bez xG: {n_missing} z {len(out)}")
    print(f"Mecze z innym wynikiem w obu źródłach: {goals_differ.sum()}")
    print(f"Mecze z datą różniącą się o więcej niż 1 dzień: {(days_apart > 1).sum()}")

    # kolumny kontrolne nie są już potrzebne
    return out.drop(columns=["US_Date", "US_FTHG", "US_FTAG"])