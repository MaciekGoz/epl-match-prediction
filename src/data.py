import pandas as pd
from pathlib import Path
import requests

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def season_code(start_year: int) -> str:
    #kod sezonu w konwencji football-data.co.uk
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


BASE_URL = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"

def download_season(start_year: int, raw_dir=RAW_DIR, overwrite=False) -> Path:
    code = season_code(start_year)
    path = Path(raw_dir) / f"E0_{code}.csv"
    if path.exists() and not overwrite:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(BASE_URL.format(code=code), timeout=30)
    response.raise_for_status()
    path.write_bytes(response.content)
    return path


def load_historical_data(start_years, cols_to_keep, raw_dir=RAW_DIR) -> pd.DataFrame:
    #wczytuje pliki dla podanych sezonów i łączy je w jedną ramkę posortowaną po dacie
    frames = []
    for year in start_years:
        path = Path(raw_dir) / f"E0_{season_code(year)}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Brak pliku: {path}")

        df = pd.read_csv(path, usecols=lambda c: c in cols_to_keep)
        df = df.reindex(columns=cols_to_keep)                     # brakujące kolumny -> NaN
        df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam"])   # puste wiersze na końcu pliku
        df["Season"] = f"{year}/{str(year + 1)[-2:]}"             # np. "2016/17"
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    data["Date"] = pd.to_datetime(data["Date"], dayfirst=True, format="mixed")
    return data.sort_values("Date", kind="stable").reset_index(drop=True)