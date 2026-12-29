"""Ocena modeli.

  rps          - błąd prognozy każdego meczu (im niższy, tym lepiej)
  walk_forward - prognozy na kolejne tygodnie, model za każdym razem uczy się od nowa
  compare      - RPS kilku modeli na tych samych meczach
  odds_proba   - prawdopodobieństwa z kursów, bez marży bukmachera
  log_loss     - druga miara błędu, mocno karze pewne siebie pomyłki
  hits         - czy najbardziej prawdopodobny wynik się sprawdził
  difference   - różnica RPS dwóch modeli z przedziałem ufności
"""
import numpy as np
import pandas as pd

VALID_SEASONS = ["2018/19", "2019/20", "2020/21", "2021/22"]  # tu wybieramy ustawienia modeli
TEST_SEASONS = ["2022/23", "2023/24", "2024/25", "2025/26"]   # tylko do końcowej oceny


def rps(proba: pd.DataFrame, result: pd.Series) -> pd.Series:
    """Porównuje P(H) oraz P(H lub D) z tym, co się stało (1 albo 0).
    Przykład: prognoza 0,5 / 0,3 / 0,2 i wygrana gospodarza:
      ((0,5 - 1)^2 + (0,8 - 1)^2) / 2 = 0,145
    """
    error_h = proba["pH"] - (result == "H")
    error_hd = proba["pH"] + proba["pD"] - (result != "A")
    return (error_h**2 + error_hd**2) / 2


def walk_forward(make_model, data: pd.DataFrame, seasons: list[str], retrain: str = "week") -> pd.DataFrame:
    """Prognozy wszystkich meczów z podanych sezonów, tydzień po tygodniu.
    Przed każdym tygodniem powstaje nowy model i uczy się na wszystkich wcześniejszych meczach.
    retrain="season" uczy model tylko raz przed sezonem: szybciej, ale mniej dokładnie.

    make_model: klasa modelu, np. PoissonModel, albo funkcja, np. lambda: LogisticModel(k=5)
    """
    to_predict = data[data["Season"].isin(seasons)]
    # tydzień trwa od poniedziałku do niedzieli
    period = to_predict["Season"] if retrain == "season" else to_predict["Date"].dt.to_period("W")
    parts = []
    for _, block in to_predict.groupby(period):
        train = data[data["Date"] < block["Date"].min()]
        parts.append(make_model().fit(train).predict_proba(block))
    return pd.concat(parts).sort_index()


def compare(models: dict, data: pd.DataFrame, seasons: list[str], retrain: str = "week") -> pd.DataFrame:
    """RPS każdego meczu (wiersze) dla każdego modelu (kolumny).

    models: nazwa -> to samo co make_model w walk_forward
    """
    result = data.loc[data["Season"].isin(seasons), "FTR"]
    return pd.DataFrame({name: rps(walk_forward(make_model, data, seasons, retrain), result)
                         for name, make_model in models.items()})


def odds_proba(matches: pd.DataFrame, columns=("AvgCH", "AvgCD", "AvgCA")) -> pd.DataFrame:
    """Kurs 2,00 to szansa 1 / 2,00 = 50%. Suma trzech szans przekracza 100% o marżę,
    dlatego dzielimy każdą przez sumę."""
    chances = 1 / matches[list(columns)]
    return chances.div(chances.sum(axis=1), axis=0).set_axis(["pH", "pD", "pA"], axis=1)


def log_loss(proba: pd.DataFrame, result: pd.Series) -> pd.Series:
    """Minus logarytm szansy, którą model dał temu, co się stało. Szansa 50% to 0,69, a 10% to 2,30."""
    chance = proba["pH"].where(result == "H", proba["pD"].where(result == "D", proba["pA"]))
    return -np.log(chance)


def hits(proba: pd.DataFrame, result: pd.Series) -> pd.Series:
    """1, jeśli wynik z najwyższą szansą się sprawdził, inaczej 0."""
    return (proba.idxmax(axis=1).str[1] == result).astype(int)


def difference(errors_a: pd.Series, errors_b: pd.Series, level: float = 0.95, draws: int = 10000) -> pd.Series:
    """Średnia różnica RPS (a minus b) na tych samych meczach. Wartość ujemna: a jest lepszy.
    Przedział ufności (bootstrap): 10000 razy losujemy mecze ze zwracaniem i liczymy średnią różnicę.
    Różnica jest istotna, jeśli przedział nie zawiera zera."""
    diff = (errors_a - errors_b).to_numpy()
    rng = np.random.default_rng(42)
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(draws)]
    low, high = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return pd.Series({"Różnica": diff.mean(), "Od": low, "Do": high, "Istotna": low > 0 or high < 0})
