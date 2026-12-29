"""Dane dla aplikacji (app.py): wszystkie rozegrane mecze razem z trwającym sezonem.

Model Dixona-Colesa potrzebuje tylko dat, drużyn i goli, więc Understat nie jest tu potrzebny.
Mecze pochodzą z trzech miejsc:
  matches.parquet                    - sezony 2015/16-2025/26, tylko odczyt
  data/raw/E0_2627.csv               - trwający sezon, pobierany z Football-Data
  data/processed/manual_matches.csv  - mecze dopisane ręcznie w aplikacji
Prognozy zapisane w aplikacji trafiają do reports/aplikacja_prognozy.csv.
Aplikacja nie zmienia plików, z których powstały wyniki w pracy.
"""
import numpy as np
import pandas as pd
import requests

from src.clean import MATCHES_PATH, PROCESSED_DIR
from src.data import RAW_DIR, download_season, load_historical_data, season_code
from src.features import WARMUP_SEASON

START_YEAR = 2026
SEASON = "2026/27"
SEASON_PATH = RAW_DIR / f"E0_{season_code(START_YEAR)}.csv"
MANUAL_PATH = PROCESSED_DIR / "manual_matches.csv"
FIXTURES_PATH = RAW_DIR / "fixtures.csv"
FORECASTS_PATH = PROCESSED_DIR.parents[1] / "reports" / "aplikacja_prognozy.csv"
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"  # najbliższe mecze z kursami

COLS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
CLOSING = ["AvgCH", "AvgCD", "AvgCA"]  # średnie kursy zamknięcia (mecze rozegrane)
CURRENT = ["AvgH", "AvgD", "AvgA"]     # średnie kursy przed meczem (mecze nadchodzące)


def download() -> None:
    # aktualne wyniki sezonu i lista najbliższych meczów
    download_season(START_YEAR, overwrite=True)
    response = requests.get(FIXTURES_URL, timeout=30)
    response.raise_for_status()
    FIXTURES_PATH.write_bytes(response.content)


def load_manual() -> pd.DataFrame:
    if not MANUAL_PATH.exists():
        return pd.DataFrame(columns=COLS)
    return pd.read_csv(MANUAL_PATH, parse_dates=["Date"])


def load_matches() -> pd.DataFrame:
    """Wszystkie rozegrane mecze od 2015/16. Kolumna Source mówi, skąd jest mecz.
    Jeśli mecz dopisany ręcznie pojawi się w Football-Data, zostaje wersja z Football-Data."""
    history = pd.read_parquet(MATCHES_PATH, columns=["Season"] + COLS + CLOSING)
    history = history[history["Season"] != WARMUP_SEASON]
    current = load_historical_data([START_YEAR], COLS + CLOSING)
    current = current.dropna(subset=["FTHG", "FTAG"])

    manual = load_manual()
    official = set(zip(current["HomeTeam"], current["AwayTeam"]))
    manual = manual[[pair not in official for pair in zip(manual["HomeTeam"], manual["AwayTeam"])]]

    parts = [history.assign(Source="Football-Data"), current.assign(Source="Football-Data")]
    if len(manual):
        parts.append(manual.assign(Season=SEASON, Source="ręcznie"))
    matches = pd.concat(parts, ignore_index=True).sort_values("Date", kind="stable").reset_index(drop=True)

    matches[["FTHG", "FTAG"]] = matches[["FTHG", "FTAG"]].astype(int)
    matches["FTR"] = np.select([matches["FTHG"] > matches["FTAG"], matches["FTHG"] < matches["FTAG"]], ["H", "A"], "D")
    return matches


def load_fixtures(matches: pd.DataFrame) -> pd.DataFrame:
    # najbliższe mecze Premier League, których nie ma jeszcze wśród rozegranych
    if not FIXTURES_PATH.exists():
        return pd.DataFrame(columns=["Date", "HomeTeam", "AwayTeam"] + CURRENT)
    fixtures = pd.read_csv(FIXTURES_PATH, encoding="utf-8-sig", encoding_errors="replace")
    fixtures = fixtures[fixtures["Div"] == "E0"]
    # Football-Data podaje czas brytyjski, w Polsce jest zawsze godzinę później
    start = pd.to_datetime(fixtures["Date"] + " " + fixtures["Time"], format="%d/%m/%Y %H:%M") + pd.Timedelta(hours=1)
    fixtures = fixtures.assign(Date=start)[["Date", "HomeTeam", "AwayTeam"] + CURRENT].sort_values("Date", kind="stable")

    season = matches[matches["Season"] == SEASON]
    played = set(zip(season["HomeTeam"], season["AwayTeam"]))
    waiting = [pair not in played for pair in zip(fixtures["HomeTeam"], fixtures["AwayTeam"])]
    return fixtures[waiting].reset_index(drop=True)


def add_match(date, home: str, away: str, goals_h: int, goals_a: int) -> None:
    # dopisuje mecz do manual_matches.csv; błędne dane kończą się komunikatem w aplikacji
    date = pd.Timestamp(date)
    if home == away:
        raise ValueError("Wybierz dwie różne drużyny.")
    if not pd.Timestamp(START_YEAR, 8, 1) <= date <= pd.Timestamp.now():
        raise ValueError(f"Data musi być z sezonu {SEASON} i nie może być z przyszłości.")
    matches = load_matches()
    same = (matches["Season"] == SEASON) & (matches["HomeTeam"] == home) & (matches["AwayTeam"] == away)
    if same.any():
        raise ValueError(f"Mecz {home} - {away} jest już w danych.")

    row = pd.DataFrame([[date, home, away, goals_h, goals_a]], columns=COLS)
    manual = load_manual()
    save_manual(pd.concat([manual, row], ignore_index=True) if len(manual) else row)


def save_manual(manual: pd.DataFrame) -> None:
    manual.to_csv(MANUAL_PATH, index=False)


def load_forecasts() -> pd.DataFrame:
    if not FORECASTS_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(FORECASTS_PATH, sep=";", decimal=",", encoding="utf-8-sig", parse_dates=["Date", "Saved"])


def save_forecasts(new: pd.DataFrame) -> int:
    """Dopisuje prognozy meczów, których jeszcze nie ma w pliku. Raz zapisanej prognozy nie zmienia,
    dzięki czemu po meczu wiadomo, co model mówił przed nim. Zwraca liczbę dopisanych meczów."""
    old = load_forecasts()
    if len(old):
        saved = set(zip(old["HomeTeam"], old["AwayTeam"]))
        new = new[[pair not in saved for pair in zip(new["HomeTeam"], new["AwayTeam"])]]
    if len(new):
        together = pd.concat([old, new], ignore_index=True) if len(old) else new
        together.to_csv(FORECASTS_PATH, sep=";", decimal=",", encoding="utf-8-sig", index=False)
    return len(new)
