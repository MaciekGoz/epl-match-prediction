"""Modele prognozujące wynik meczu.

Każdy model to klasa z tymi samymi dwiema metodami:
  fit(train)             - uczy się na rozegranych meczach
  predict_proba(matches) - zwraca prawdopodobieństwa pH, pD, pA dla podanych meczów
Dzięki temu evaluate.py może traktować wszystkie modele tak samo.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import poisson
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features import feature_columns

PROBA_COLS = ["pH", "pD", "pA"]  # wygrana gospodarza, remis, wygrana gościa
MAX_GOALS = 10                   # wyniki powyżej 10 goli jednej drużyny pomijamy
HALF_LIFE = 365                  # Dixon-Coles: po tylu dniach waga meczu spada o połowę


class PoissonModel:
    """Gole każdej drużyny mają rozkład Poissona. Oczekiwana liczba goli:
      gospodarz: exp(base + home_adv + attack[gospodarz] + defence[gość])
      gość:      exp(base + attack[gość] + defence[gospodarz])
    """

    def __init__(self, alpha=1e-3):
        self.alpha = alpha  # siła regularyzacji: ściąga oceny drużyn w stronę średniej (0)

    def fit(self, train: pd.DataFrame, weights=None):
        # weights: waga każdego meczu; None = wszystkie mecze ważą tyle samo
        # dwa wiersze na mecz: kto strzela, komu strzela, czy gra u siebie, ile goli
        home = pd.DataFrame({"team": train["HomeTeam"], "opponent": train["AwayTeam"],
                             "is_home": 1.0, "goals": train["FTHG"]})
        away = pd.DataFrame({"team": train["AwayTeam"], "opponent": train["HomeTeam"],
                             "is_home": 0.0, "goals": train["FTAG"]})
        rows = pd.concat([home, away], ignore_index=True)

        # nazwa drużyny -> kolumny 0/1, po jednej na drużynę
        attack = pd.get_dummies(rows["team"], dtype=float)
        defence = pd.get_dummies(rows["opponent"], dtype=float)
        X = np.column_stack([attack, defence, rows["is_home"]])

        reg = PoissonRegressor(alpha=self.alpha, max_iter=1000, tol=1e-7)
        both = None if weights is None else np.concatenate([weights, weights])  # waga dla obu wierszy
        reg.fit(X, rows["goals"], sample_weight=both)

        n = attack.shape[1]
        self.base = reg.intercept_
        self.attack = pd.Series(reg.coef_[:n], index=attack.columns)
        self.defence = pd.Series(reg.coef_[n:2 * n], index=defence.columns)
        self.home_adv = reg.coef_[-1]
        return self

    def expected_goals(self, matches: pd.DataFrame):
        # drużyna nieobecna w danych treningowych dostaje 0, czyli średnią ligi
        def rating(ratings, teams):
            return teams.map(ratings).fillna(0.0).to_numpy(dtype=float)

        home, away = matches["HomeTeam"], matches["AwayTeam"]
        goals_h = np.exp(self.base + self.home_adv
                         + rating(self.attack, home) + rating(self.defence, away))
        goals_a = np.exp(self.base
                         + rating(self.attack, away) + rating(self.defence, home))
        return goals_h, goals_a

    def score_matrix(self, matches: pd.DataFrame) -> np.ndarray:
        # dla każdego meczu tabela 11 x 11: [gole gospodarza, gole gościa] -> prawdopodobieństwo
        goals_h, goals_a = self.expected_goals(matches)
        k = np.arange(MAX_GOALS + 1)
        p_h = poisson.pmf(k, goals_h[:, None])
        p_a = poisson.pmf(k, goals_a[:, None])
        return p_h[:, :, None] * p_a[:, None, :]

    def predict_proba(self, matches: pd.DataFrame) -> pd.DataFrame:
        scores = self.score_matrix(matches)
        k = np.arange(MAX_GOALS + 1)
        diff = k[:, None] - k[None, :]  # różnica goli w każdej komórce tabeli

        proba = np.column_stack([
            scores[:, diff > 0].sum(axis=1),   # gospodarz strzelił więcej
            scores[:, diff == 0].sum(axis=1),  # po równo
            scores[:, diff < 0].sum(axis=1),   # gość strzelił więcej
        ])
        proba = proba / proba.sum(axis=1, keepdims=True)  # suma dokładnie 1
        return pd.DataFrame(proba, columns=PROBA_COLS, index=matches.index)


class DixonColesModel(PoissonModel):
    """PoissonModel z dwiema zmianami (Dixon i Coles, 1997):
      1. nowsze mecze ważą więcej: po half_life dniach waga meczu spada o połowę,
      2. parametr rho poprawia szanse wyników 0:0, 1:0, 0:1 i 1:1.
    """

    def __init__(self, half_life=HALF_LIFE, alpha=1e-3):
        super().__init__(alpha)
        self.half_life = half_life

    def fit(self, train: pd.DataFrame):
        days_ago = (train["Date"].max() - train["Date"]).dt.days.to_numpy()
        weights = 0.5 ** (days_ago / self.half_life)
        super().fit(train, weights)  # atak, obrona, base i home_adv jak w PoissonModel

        # rho: wartość, przy której prawdziwe wyniki są najbardziej prawdopodobne
        goals_h, goals_a = self.expected_goals(train)
        home, away = train["FTHG"].to_numpy(), train["FTAG"].to_numpy()

        def loss(rho):
            tau = np.ones(len(train))
            for (i, j), factor in low_score_factors(goals_h, goals_a, rho).items():
                cell = (home == i) & (away == j)
                tau[cell] = factor[cell]
            return -np.sum(weights * np.log(tau))

        self.rho = minimize_scalar(loss, bounds=(-0.2, 0.2), method="bounded").x
        return self

    def score_matrix(self, matches: pd.DataFrame) -> np.ndarray:
        scores = super().score_matrix(matches)
        goals_h, goals_a = self.expected_goals(matches)
        for (i, j), factor in low_score_factors(goals_h, goals_a, self.rho).items():
            scores[:, i, j] *= factor
        return scores


def low_score_factors(goals_h, goals_a, rho) -> dict:
    # przez ile mnożymy szansę wyniku (gole gospodarza, gole gościa); inne wyniki bez zmian
    return {
        (0, 0): 1 - goals_h * goals_a * rho,
        (1, 0): 1 + goals_a * rho,
        (0, 1): 1 + goals_h * rho,
        (1, 1): np.full(len(goals_h), 1 - rho),
    }


# ---------- punkt odniesienia ----------

class FrequencyModel:
    """Nie patrzy na drużyny: każdemu meczowi daje częstości H, D i A z wcześniejszych meczów."""

    def fit(self, train: pd.DataFrame):
        self.shares = train["FTR"].value_counts(normalize=True)
        return self

    def predict_proba(self, matches: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame([self.shares[["H", "D", "A"]].to_list()] * len(matches),
                            columns=PROBA_COLS, index=matches.index)


# ---------- modele na cechach ----------

def select_features(X: pd.DataFrame, y: pd.Series, k: int, max_corr: float) -> pd.DataFrame:
    """Wybiera najwyżej k cech i zwraca tabelę z decyzją dla każdej cechy:
      1. ranking: im wyższe F (ANOVA), tym bardziej cecha różni się między H, D i A,
      2. idziemy od góry rankingu i pomijamy cechę, jeśli jej korelacja z którąś
         z już wybranych jest większa niż max_corr (wnosi tę samą informację).
    """
    f_values, _ = f_classif(X, y)
    ranking = pd.Series(f_values, index=X.columns).sort_values(ascending=False)
    corr = X.corr(method="spearman").abs()

    selected, rows = [], []
    for name, f_value in ranking.items():
        similar = corr.loc[name, selected]  # korelacje z cechami, które już wybraliśmy
        closest = similar.idxmax() if selected else None

        if selected and similar[closest] > max_corr:
            decision = "powtórzenie"
        elif len(selected) == k:
            decision = "poza limitem"
        else:
            decision = "wybrana"
        rows.append({"Cecha": name, "F": f_value, "Najbliższa wybrana": closest,
                     "Korelacja": similar.max(), "Decyzja": decision})
        if decision == "wybrana":
            selected.append(name)
    return pd.DataFrame(rows).set_index("Cecha")


class LogisticModel:
    """Regresja logistyczna na różnicach cech (gospodarz minus gość).
    Całe przygotowanie danych jest wewnątrz fit, więc uczy się tylko na danych uczących.
    """

    def __init__(self, k=3, max_corr=1.0, alpha=1, missing="elo"):
        # wartości domyślne wybrane na sezonach 2018/19-2021/22 (notebooks/04_modele.ipynb)
        self.k = k                # ile cech najwyżej wybieramy
        self.max_corr = max_corr  # powyżej tej korelacji cecha jest powtórzeniem (1.0 = nic nie pomijamy)
        self.alpha = alpha        # siła regularyzacji: ściąga współczynniki w stronę 0
        self.missing = missing    # czym zastąpić brak formy beniaminka w prognozie: "zero" albo "elo"

    def fill_missing(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.missing == "zero":
            return X.fillna(0)  # brak różnicy między drużynami
        # "elo": taka różnica formy, jaka zwykle towarzyszy takiej różnicy Elo
        return X.apply(lambda column: column.fillna(self.per_elo[column.name] * X["elo_diff"]))

    def fit(self, train: pd.DataFrame):
        # uczymy się tylko na meczach, w których obie drużyny mają już formę
        X = train[feature_columns(train, "diff")].dropna()
        y = train.loc[X.index, "FTR"]

        # o ile zmienia się różnica formy, gdy różnica Elo rośnie o 1 (potrzebne w fill_missing)
        cov = X.cov()["elo_diff"]
        self.per_elo = cov / cov["elo_diff"]

        self.selection = select_features(X, y, self.k, self.max_corr)  # tabela ze wszystkimi cechami
        self.features = list(self.selection.index[self.selection["Decyzja"] == "wybrana"])
        self.model = make_pipeline(StandardScaler(), LogisticRegression(alpha=self.alpha, max_iter=2000))
        self.model.fit(X[self.features], y)
        return self

    def predict_proba(self, matches: pd.DataFrame) -> pd.DataFrame:
        X = self.fill_missing(matches[feature_columns(matches, "diff")])[self.features]
        proba = pd.DataFrame(self.model.predict_proba(X), columns=self.model.classes_, index=matches.index)
        # scikit-learn układa klasy alfabetycznie (A, D, H), a my zawsze zwracamy H, D, A
        return proba[["H", "D", "A"]].set_axis(PROBA_COLS, axis=1)


class XGBoostModel:
    """XGBoost na różnicach cech: wiele małych drzew, każde następne poprawia błędy poprzednich.
    Drzewa nie wymagają skalowania i same radzą sobie z brakiem formy beniaminka.
    """

    def __init__(self, k=3, max_depth=1, n_estimators=50, learning_rate=0.1, min_child_weight=1,
                 subsample=0.6, colsample_bytree=1.0, reg_lambda=1):
        # wartości domyślne wybrane na sezonach 2018/19-2021/22 (notebooks/04_modele.ipynb)
        self.k = k  # ile cech o najwyższym F dostaje model (25 = wszystkie)
        self.params = {
            "max_depth": max_depth,                # ile pytań z rzędu może zadać jedno drzewo
            "n_estimators": n_estimators,          # ile drzew
            "learning_rate": learning_rate,        # jak mocno każde drzewo poprawia prognozę
            "min_child_weight": min_child_weight,  # im więcej, tym więcej meczów musi zostać w gałęzi
            "subsample": subsample,                # jaką część meczów widzi każde drzewo
            "colsample_bytree": colsample_bytree,  # jaką część cech widzi każde drzewo
            "reg_lambda": reg_lambda,              # im więcej, tym ostrożniejsze poprawki
        }

    def fit(self, train: pd.DataFrame):
        X = train[feature_columns(train, "diff")]
        y = train["FTR"]

        full = X.dropna()  # F liczymy na meczach, w których obie drużyny mają już formę
        self.selection = select_features(full, y[full.index], self.k, max_corr=1.0)
        self.features = list(self.selection.index[self.selection["Decyzja"] == "wybrana"])

        self.model = XGBClassifier(**self.params, random_state=42)  # 42: zawsze te same losowania
        self.model.fit(X[self.features], y.map({"H": 0, "D": 1, "A": 2}))  # XGBoost wymaga liczb 0, 1, 2
        return self

    def predict_proba(self, matches: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(self.model.predict_proba(matches[self.features]), columns=PROBA_COLS, index=matches.index)


class RandomForestModel:
    """Las losowy na różnicach cech: każde drzewo uczy się osobno na losowej części meczów,
    a prognoza to średnia ze wszystkich drzew. Skalowanie jest niepotrzebne, brak formy zostaje brakiem.
    """

    def __init__(self, k=3, max_depth=6, min_samples_leaf=20, max_features=0.34, max_samples=0.3, n_estimators=300):
        self.k = k  # ile cech o najwyższym F dostaje model (25 = wszystkie)
        self.params = {
            "max_depth": max_depth,                # ile pytań z rzędu może zadać jedno drzewo
            "min_samples_leaf": min_samples_leaf,  # ile meczów musi zostać w każdej końcowej gałęzi
            "max_features": max_features,          # jaką część cech drzewo rozważa przy każdym pytaniu
            "max_samples": max_samples,            # jaką część meczów losuje każde drzewo
            "n_estimators": n_estimators,          # ile drzew; więcej nie przeucza lasu, ale wydłuża liczenie
        }

    def fit(self, train: pd.DataFrame):
        X = train[feature_columns(train, "diff")]
        y = train["FTR"]

        full = X.dropna()  # F liczymy na meczach, w których obie drużyny mają już formę
        self.selection = select_features(full, y[full.index], self.k, max_corr=1.0)
        self.features = list(self.selection.index[self.selection["Decyzja"] == "wybrana"])

        self.model = RandomForestClassifier(**self.params, random_state=42, n_jobs=-1)
        self.model.fit(X[self.features], y)
        return self

    def predict_proba(self, matches: pd.DataFrame) -> pd.DataFrame:
        proba = pd.DataFrame(self.model.predict_proba(matches[self.features]),
                             columns=self.model.classes_, index=matches.index)
        return proba[["H", "D", "A"]].set_axis(PROBA_COLS, axis=1)  # z kolejności A, D, H na H, D, A
