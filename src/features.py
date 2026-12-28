"""Buduje cechy modelu z tabeli meczów (matches.parquet).

Zasada: cecha meczu może korzystać tylko z meczów rozegranych wcześniej.
Powstają trzy grupy cech, każda w wersji _H (gospodarz), _A (gość), _diff (różnica):
  form_*  - średnie z ostatnich WINDOW meczów drużyny (gole, xG, strzały, rożne, kartki, punkty, ...)
  elo_*   - ocena siły drużyny przed meczem
  rest_*  - dni od poprzedniego meczu ligowego

Wynik: data/processed/features.parquet, jeden wiersz = jeden mecz.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.clean import MATCHES_PATH, ODDS_COLS, PROCESSED_DIR

FEATURES_PATH = PROCESSED_DIR / "features.parquet"

WINDOW = 38               # z ilu ostatnich meczów liczymy formę (38 = jeden pełny sezon)
MIN_MATCHES = 3           # przy mniejszej historii forma = NaN (początek sezonu beniaminka)
WARMUP_SEASON = "2014/15" # sezon tylko do rozgrzania cech, nie trafia do wyniku

ELO_START = 1500          # ocena początkowa wszystkich drużyn w pierwszym sezonie
ELO_K = 20                # jak mocno jeden mecz zmienia ocenę
MAX_REST = 14             # dłuższe przerwy (np. letnia) skracamy do 14 dni

ID_COLS = ["MatchID", "Season", "Date", "HomeTeam", "AwayTeam"]
TARGET_COLS = ["FTHG", "FTAG", "FTR"]
FEATURE_PREFIXES = ("form_", "elo_", "rest_")

# statystyka -> (kolumna gospodarza, kolumna gościa) w matches
# w formacie długim powstaje z tego wersja _for (drużyna) i _against (jej rywal)
STATS = {
    "goals": ("FTHG", "FTAG"),
    "xG": ("xG_H", "xG_A"),
    "npxG": ("npxG_H", "npxG_A"),
    "shots": ("HS", "AS"),
    "sot": ("HST", "AST"),
    "deep": ("Deep_H", "Deep_A"),
    "corners": ("HC", "AC"),   # rzuty rożne
    "fouls": ("HF", "AF"),     # faule popełnione
    "yellow": ("HY", "AY"),    # żółte kartki
    "red": ("HR", "AR"),       # czerwone kartki
}


# ---------- format długi ----------

def to_long(matches: pd.DataFrame) -> pd.DataFrame:
    # z jednego wiersza na mecz robimy dwa: mecz oczami gospodarza i oczami gościa
    sides = []
    for is_home in (True, False):
        me, opp = (0, 1) if is_home else (1, 0)
        side = "H" if is_home else "A"
        df = pd.DataFrame({
            "MatchID": matches["MatchID"],
            "Season": matches["Season"],
            "Date": matches["Date"],
            "Team": matches["HomeTeam" if is_home else "AwayTeam"],
            "Side": side,
        })
        for name, cols in STATS.items():
            df[f"{name}_for"] = matches[cols[me]].astype(float)
            df[f"{name}_against"] = matches[cols[opp]].astype(float)
        df["points"] = np.select([matches["FTR"] == side, matches["FTR"] == "D"], [3.0, 1.0], 0.0)
        df["xPts"] = matches[f"xPts_{side}"].astype(float)
        df["PPDA_att"] = matches[f"PPDA_att_{side}"].astype(float)
        df["PPDA_def"] = matches[f"PPDA_def_{side}"].astype(float)
        sides.append(df)

    long = pd.concat(sides, ignore_index=True)
    return long.sort_values(["Date", "MatchID"], kind="stable").reset_index(drop=True)


def add_spell(long: pd.DataFrame) -> pd.DataFrame:
    # numer nieprzerwanego pobytu w lidze. Po spadku i powrocie zaczyna się nowy pobyt,
    # dzięki czemu forma beniaminka nie sięga do meczów sprzed kilku lat
    team_seasons = long[["Team", "Season"]].drop_duplicates().copy()
    team_seasons["year"] = team_seasons["Season"].str[:4].astype(int)
    team_seasons = team_seasons.sort_values(["Team", "year"])
    new_spell = team_seasons.groupby("Team")["year"].diff() != 1
    team_seasons["Spell"] = new_spell.astype(int).groupby(team_seasons["Team"]).cumsum()
    return long.merge(team_seasons.drop(columns="year"), on=["Team", "Season"],
                      how="left", validate="many_to_one")


# ---------- forma i odpoczynek ----------

def add_form(long: pd.DataFrame, window=WINDOW, min_matches=MIN_MATCHES) -> pd.DataFrame:
    stat_cols = [f"{name}_{s}" for name in STATS for s in ("for", "against")]
    stat_cols += ["points", "xPts", "PPDA_att", "PPDA_def"]

    def past_mean(s):
        # shift(1) przesuwa wartości o jeden mecz, więc bieżący mecz nie wchodzi do średniej
        return s.shift(1).rolling(window, min_periods=min_matches).mean()

    form = long.groupby(["Team", "Spell"])[stat_cols].transform(past_mean)

    # iloraz średnich = iloraz sum, bo obie średnie są z tych samych meczów
    form["PPDA"] = form["PPDA_att"] / form["PPDA_def"]
    form = form.drop(columns=["PPDA_att", "PPDA_def"]).add_prefix("form_")
    return pd.concat([long, form], axis=1)


def add_rest(long: pd.DataFrame) -> pd.DataFrame:
    days = long.groupby(["Team", "Spell"])["Date"].diff().dt.days
    long["rest_days"] = days.fillna(MAX_REST).clip(upper=MAX_REST)
    return long


# ---------- Elo ----------

def compute_elo(matches: pd.DataFrame, k=ELO_K) -> pd.DataFrame:
    # podstawowa wersja Elo (Hvattum i Arntzen, 2010), bez przewagi boiska w ocenach
    # idziemy mecz po meczu: zapisujemy oceny sprzed meczu, potem je poprawiamy o wynik
    ratings = {}
    rows = []
    for _, season in matches.groupby("Season", sort=True):
        teams = set(season["HomeTeam"]) | set(season["AwayTeam"])
        relegated = [ratings[t] for t in sorted(set(ratings) - teams)]
        # beniaminek dostaje średnią ocenę drużyn, które spadły (średnia ligi zostaje 1500)
        start = float(np.mean(relegated)) if relegated else ELO_START
        ratings = {t: ratings.get(t, start) for t in teams}

        for match_id, home, away, result in zip(season["MatchID"], season["HomeTeam"],
                                                season["AwayTeam"], season["FTR"]):
            rows.append((match_id, ratings[home], ratings[away]))
            expected = 1 / (1 + 10 ** ((ratings[away] - ratings[home]) / 400))
            score = {"H": 1.0, "D": 0.5, "A": 0.0}[result]
            change = k * (score - expected)
            ratings[home] += change
            ratings[away] -= change
    return pd.DataFrame(rows, columns=["MatchID", "elo_H", "elo_A"])


# ---------- złożenie w całość ----------

def feature_columns(df: pd.DataFrame, kind=None) -> list[str]:
    # lista kolumn, które wolno podać modelowi (bez wyniku i bez kursów)
    # kind="diff" zwraca same różnice, kind=None wszystkie cechy
    cols = [c for c in df.columns if c.startswith(FEATURE_PREFIXES)]
    return [c for c in cols if c.endswith("_diff")] if kind == "diff" else cols


def make_features(matches: pd.DataFrame, window=WINDOW, min_matches=MIN_MATCHES) -> pd.DataFrame:
    matches = matches.sort_values(["Date", "MatchID"], kind="stable").reset_index(drop=True)

    long = add_rest(add_form(add_spell(to_long(matches)), window, min_matches))
    team_cols = [c for c in long.columns if c.startswith(("form_", "rest_"))]

    out = matches[ID_COLS + TARGET_COLS + ODDS_COLS]
    for side in ("H", "A"):
        part = long.loc[long["Side"] == side, ["MatchID"] + team_cols]
        part = part.rename(columns={c: f"{c}_{side}" for c in team_cols})
        out = out.merge(part, on="MatchID", validate="one_to_one")
    out = out.merge(compute_elo(matches), on="MatchID", validate="one_to_one")

    diffs = {f"{c}_diff": out[f"{c}_H"] - out[f"{c}_A"] for c in team_cols + ["elo"]}
    return pd.concat([out, pd.DataFrame(diffs)], axis=1)


def build_features(matches=None, window=WINDOW, out_path=FEATURES_PATH) -> pd.DataFrame:
    if matches is None:
        matches = pd.read_parquet(MATCHES_PATH)
    features = make_features(matches, window)
    features = features[features["Season"] != WARMUP_SEASON].reset_index(drop=True)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(out_path, index=False)
    print(f"Zapisano {len(features)} meczów i {len(feature_columns(features))} cech: {out_path.name}")
    return features


# ---------- test na wyciek danych ----------

def check_no_leakage(matches: pd.DataFrame, n_dates=20, window=WINDOW, seed=0) -> None:
    """Losuje dni meczowe i dla każdego niszczy wszystkie wyniki i statystyki od tego dnia włącznie.
    Cechy meczów z tego dnia i wcześniejszych nie mogą się zmienić. Jeśli się zmienią,
    to znaczy, że cecha korzysta z informacji niedostępnej przed meczem."""
    rng = np.random.default_rng(seed)
    original = make_features(matches, window)
    cols = feature_columns(original)
    stat_cols = [c for pair in STATS.values() for c in pair]
    stat_cols += [f"{c}_{s}" for c in ("xPts", "PPDA_att", "PPDA_def") for s in ("H", "A")]

    dates = matches.loc[matches["Season"] != WARMUP_SEASON, "Date"].unique()
    for date in rng.choice(dates, size=n_dates, replace=False):
        future = matches["Date"] >= date
        broken = matches.copy()
        broken[stat_cols] = broken[stat_cols].astype(float)
        broken.loc[future, stat_cols] = rng.uniform(50, 100, size=(future.sum(), len(stat_cols)))
        broken.loc[future, "FTR"] = rng.choice(["H", "D", "A"], size=future.sum())

        known = original["Date"] <= date
        changed = make_features(broken, window)
        pd.testing.assert_frame_equal(original.loc[known, cols], changed.loc[known, cols])
    print(f"Brak wycieku: cechy bez zmian dla {n_dates} losowych dni")


if __name__ == "__main__":
    build_features()
