"""Łączy dane z Football-Data i Understat w jedną tabelę: jeden wiersz = jeden mecz.

Wynik zapisywany jest w data/processed/matches.parquet. Korzystają z niego
features.py (cechy) oraz modele oparte na samych golach (Poisson, Dixon-Coles).
"""
from pathlib import Path

import pandas as pd

from src.data import RAW_DIR, load_historical_data
from src.understat import load_xg, merge_xg, missing_teams

SEASONS = range(2014, 2026)  # lata rozpoczęcia sezonów: 2014/15 - 2025/26
MATCHES_PER_SEASON = 380
PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
MATCHES_PATH = PROCESSED_DIR / "matches.parquet"

ODDS_COLS = ["PSCH", "PSCD", "PSCA",      # kursy zamknięcia Pinnacle
             "AvgCH", "AvgCD", "AvgCA"]   # średnie kursy zamknięcia rynku

COLS = ["Date", "HomeTeam", "AwayTeam", "Referee",       # informacje o spotkaniu
        "FTHG", "FTAG", "FTR",                           # wynik końcowy
        "HTHG", "HTAG", "HTR",                           # wynik do przerwy
        "HS", "AS", "HST", "AST", "HC", "AC",            # strzały i rzuty rożne
        "HF", "AF", "HY", "AY", "HR", "AR"] + ODDS_COLS  # faule i kartki, kursy

# liczniki, które przez puste wiersze w plikach csv wczytują się jako 2.0 zamiast 2
COUNT_COLS = ["FTHG", "FTAG", "HTHG", "HTAG", "HS", "AS", "HST", "AST",
              "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR"]


def check_matches(matches: pd.DataFrame) -> None:
    # przerywa pracę, jeśli dane są niespójne - lepiej tutaj niż po cichu w modelu
    per_season = matches.groupby("Season").size()
    if not (per_season == MATCHES_PER_SEASON).all():
        raise ValueError(f"Zła liczba meczów w sezonie:\n{per_season}")

    if matches.duplicated(["Season", "HomeTeam", "AwayTeam"]).any():
        raise ValueError("Powtórzony mecz (ta sama para i sezon)")

    n_missing = matches.drop(columns=ODDS_COLS).isna().sum()
    if n_missing.any():
        raise ValueError(f"Braki poza kursami:\n{n_missing[n_missing > 0]}")

    diff = matches["FTHG"] - matches["FTAG"]
    expected = diff.map(lambda d: "H" if d > 0 else "A" if d < 0 else "D")
    if (expected != matches["FTR"]).any():
        raise ValueError("Kolumna FTR nie zgadza się z golami")


def build_matches(start_years=SEASONS, raw_dir=RAW_DIR, out_path=MATCHES_PATH) -> pd.DataFrame:
    matches = load_historical_data(start_years, COLS, raw_dir)
    xg = load_xg(start_years, Path(raw_dir) / "understat")

    missing = missing_teams(matches, xg)
    if missing:
        raise ValueError(f"Dopisz do TEAM_MAP w understat.py: {missing}")

    matches = merge_xg(matches, xg)
    check_matches(matches)

    # literówki w pliku źródłowym: spacja na końcu nazwiska i mała litera
    matches["Referee"] = matches["Referee"].str.strip().replace({"l Mason": "L Mason"})

    matches[COUNT_COLS] = matches[COUNT_COLS].astype(int)
    matches.insert(0, "MatchID", range(len(matches)))  # numer meczu w kolejności dat

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(out_path, index=False)
    print(f"Zapisano {len(matches)} meczów: {out_path.name}")
    return matches


if __name__ == "__main__":
    build_matches()
