"""Scraper drużynowych statystyk meczowych Understat (xG, npxG, xPts, PPDA, Deep)
z publicznego archiwum internetu (Wayback Machine, web.archive.org).

Od listopada 2026 understat.com jest niedostępny (strona "We will come back soon"),
dlatego dane pobierane są z kopii zarchiwizowanych przed awarią. Dla każdego sezonu:
  1) szukamy w indeksie archiwum (CDX API) kopii wewnętrznego zapytania strony
     /getLeagueData/EPL/<rok>, które zwraca JSON;
  2) jeśli jej nie ma albo jest niepełna, szukamy kopii strony /league/EPL/<rok>,
     w której kodzie dane są zapisane jako JSON.parse('...').
Kopię przyjmujemy dopiero wtedy, gdy zawiera komplet 380 rozegranych meczów.
Skąd pochodzi każdy sezon, zapisujemy w pliku sources.csv (do opisu w pracy).
"""
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests

LEAGUE = "EPL"
MATCHES_PER_SEASON = 380
OUTAGE_DATE = "20261101"  # bierzemy tylko kopie sprzed awarii Understat
ARCHIVE = "https://web.archive.org"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "understat"
SOURCES_PATH = RAW_DIR / "sources.csv"

# nazwy z Understat -> nazwy z Football-Data
# jeśli missing_teams() coś zwróci, dopisz brakującą parę tutaj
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


# ---------- komunikacja z archiwum ----------

def _get(url: str, params=None, retries=5, delay=5.0) -> requests.Response:
    # archiwum ogranicza liczbę zapytań na minutę (status 429) i bywa wolne,
    # więc po odmowie czekamy coraz dłużej i próbujemy ponownie
    last = "brak odpowiedzi"
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, params=params, timeout=90)
            if response.status_code == 200:
                time.sleep(delay)  # przerwa między zapytaniami, żeby nie obciążać archiwum
                return response
            last = f"status {response.status_code}"
            wait = int(response.headers.get("Retry-After", 30 * attempt))
        except requests.RequestException as e:
            last = type(e).__name__
            wait = 30 * attempt
        print(f"  archiwum: {last}, ponawiam za {wait} s (próba {attempt}/{retries})")
        time.sleep(wait)
    raise RuntimeError(f"Archiwum nie odpowiada ({last}): {url}")


def list_snapshots(path: str) -> list[str]:
    # znaczniki czasu kopii danego adresu, od najnowszej, tylko sprzed awarii
    response = _get(f"{ARCHIVE}/cdx/search/cdx", params={
        "url": f"understat.com/{path}",
        "output": "json",
        "filter": "statuscode:200",
        "to": OUTAGE_DATE,
        "fl": "timestamp",
    })
    rows = response.json()[1:] if response.text.strip() else []  # pierwszy wiersz to nagłówek
    return sorted({r[0] for r in rows}, reverse=True)


def fetch_snapshot(timestamp: str, path: str) -> str:
    # "id_" = oryginalna treść strony, bez paska i skryptów archiwum
    return _get(f"{ARCHIVE}/web/{timestamp}id_/https://understat.com/{path}").text


# ---------- odczyt danych z kopii ----------

def _parse_embedded(html: str) -> dict | None:
    # dane wklejone w kod strony:  var teamsData = JSON.parse('\x7B...');
    found = dict(re.findall(r"var\s+(\w+)\s*=\s*JSON\.parse\('(.*?)'\)", html))
    if "datesData" not in found or "teamsData" not in found:
        return None

    def decode(s):
        s = re.sub(r"\\x([0-9a-fA-F]{2})", lambda m: chr(int(m.group(1), 16)), s)
        return json.loads(s)

    try:
        return {"dates": decode(found["datesData"]), "teams": decode(found["teamsData"])}
    except json.JSONDecodeError:
        return None  # kopia obcięta w połowie danych


def _parse_api(text: str) -> dict | None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if "dates" not in data or "teams" not in data:
        return None
    return {"dates": data["dates"], "teams": data["teams"]}


def _is_true(value) -> bool:
    return str(value).lower() in ("true", "1")


def _n_played(data: dict) -> int:
    return sum(_is_true(m.get("isResult")) for m in data["dates"])


# ---------- pobieranie sezonu ----------

def download_season(start_year: int, raw_dir=RAW_DIR, overwrite=False,
                    max_tries=5) -> tuple[Path, dict]:
    path = Path(raw_dir) / f"{LEAGUE}_{start_year}.json"
    if path.exists() and not overwrite:
        return path, {}

    attempts = [
        (f"getLeagueData/{LEAGUE}/{start_year}", _parse_api),   # sposób 1: JSON
        (f"league/{LEAGUE}/{start_year}", _parse_embedded),     # sposób 2: kod strony
    ]
    for archive_path, parser in attempts:
        for timestamp in list_snapshots(archive_path)[:max_tries]:
            data = parser(fetch_snapshot(timestamp, archive_path))
            if data is None or _n_played(data) != MATCHES_PER_SEASON:
                continue  # kopia niepełna albo obcięta, próbujemy starszej

            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data), encoding="utf-8")
            source = {
                "season": f"{start_year}/{str(start_year + 1)[-2:]}",
                "snapshot": timestamp,
                "url": f"{ARCHIVE}/web/{timestamp}/https://understat.com/{archive_path}",
                "method": "json" if parser is _parse_api else "html",
            }
            return path, source

    raise RuntimeError(f"Brak pełnej kopii sezonu {start_year}/{str(start_year + 1)[-2:]} w archiwum")


def download_all(start_years, raw_dir=RAW_DIR, overwrite=False) -> list[Path]:
    sources_path = Path(raw_dir) / "sources.csv"
    sources = pd.read_csv(sources_path, dtype=str) if sources_path.exists() else pd.DataFrame()

    paths = []
    for year in start_years:
        path, source = download_season(year, raw_dir, overwrite)
        paths.append(path)
        if source:
            print(f"Pobrano {source['season']} z kopii {source['snapshot']} ({source['method']})")
            sources = pd.concat([sources, pd.DataFrame([source])], ignore_index=True)
            sources = sources.drop_duplicates(subset="season", keep="last")
            sources.to_csv(sources_path, index=False)
    return paths


# ---------- parsowanie ----------

def parse_season(data: dict, start_year: int) -> pd.DataFrame:
    # 1) statystyki drużyn z części "teams", klucz: (drużyna, data meczu)
    team_stats = {}
    for team in data["teams"].values():
        for m in team["history"]:
            # PPDA = podania rywala (att) / akcje obronne drużyny (def); zapisujemy obie liczby osobno,
            # bo iloraz z jednego meczu bywa skrajny, a w features.py liczymy iloraz sum z kilku meczów
            ppda = m["ppda"]
            team_stats[(team["title"], m["date"])] = {
                "npxG": float(m["npxG"]),
                "xPts": float(m["xpts"]),
                "PPDA_att": float(ppda["att"]),
                "PPDA_def": float(ppda["def"]),
                "Deep": int(m["deep"]),
            }

    # 2) jeden wiersz na rozegrany mecz z części "dates"
    rows = []
    for m in data["dates"]:
        if not _is_true(m["isResult"]):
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


# ---------- łączenie z Football-Data ----------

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

    return out.drop(columns=["US_Date", "US_FTHG", "US_FTAG"])