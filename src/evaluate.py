"""Ocena modeli.

  rps          - błąd prognozy każdego meczu (im niższy, tym lepiej)
  walk_forward - prognozy na kolejne tygodnie, model za każdym razem uczy się od nowa
  compare      - RPS kilku modeli na tych samych meczach
"""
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


def walk_forward(make_model, data: pd.DataFrame, seasons: list[str]) -> pd.DataFrame:
    """Prognozy wszystkich meczów z podanych sezonów, tydzień po tygodniu.
    Przed każdym tygodniem powstaje nowy model i uczy się na wszystkich wcześniejszych meczach.

    make_model: klasa modelu, np. PoissonModel, albo funkcja, np. lambda: LogisticModel(k=5)
    """
    to_predict = data[data["Season"].isin(seasons)]
    parts = []
    for _, week in to_predict.groupby(to_predict["Date"].dt.to_period("W")):  # od poniedziałku do niedzieli
        train = data[data["Date"] < week["Date"].min()]
        parts.append(make_model().fit(train).predict_proba(week))
    return pd.concat(parts).sort_index()


def compare(models: dict, data: pd.DataFrame, seasons: list[str]) -> pd.DataFrame:
    """RPS każdego meczu (wiersze) dla każdego modelu (kolumny).

    models: nazwa -> to samo co make_model w walk_forward
    """
    result = data.loc[data["Season"].isin(seasons), "FTR"]
    return pd.DataFrame({name: rps(walk_forward(make_model, data, seasons), result)
                         for name, make_model in models.items()})
