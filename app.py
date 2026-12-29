"""Aplikacja: prognozy meczów Premier League modelem Dixona-Colesa.

Uruchomienie z głównego folderu projektu:
    streamlit run app.py

Model uczy się przy starcie na wszystkich rozegranych meczach i od nowa po każdej zmianie danych.
Dane przygotowuje src/live.py, model jest ten sam co w pracy (src/models.py).
"""
import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

from src import live
from src.clean import MATCHES_PATH
from src.evaluate import hits, odds_proba, rps, walk_forward
from src.models import HALF_LIFE, DixonColesModel

HOME, DRAW, AWAY = "#257de0", "#00b894", "#f47230"  # te same kolory co na wykresach w pracy
INK = "#333333"
SHOWN_GOALS = 6  # tabela goli pokazuje wyniki od 0:0 do 6:6
DAYS = ["poniedziałek", "wtorek", "środa", "czwartek", "piątek", "sobota", "niedziela"]
QUALITY_PATH = "reports/wyniki_jakosc.csv"


def pl(x, digits=2) -> str:
    return f"{x:.{digits}f}".replace(".", ",")  # przecinek zamiast kropki


# ---------- model ----------

@st.cache_resource
def train(matches: pd.DataFrame) -> DixonColesModel:
    return DixonColesModel().fit(matches)


@st.cache_data
def season_forecasts(matches: pd.DataFrame) -> pd.DataFrame:
    # jak w pracy: przed każdym tygodniem model uczy się tylko na wcześniejszych meczach
    return walk_forward(DixonColesModel, matches, [live.SEASON])


def score_table(model, match: pd.DataFrame) -> pd.DataFrame:
    # szansa każdego dokładnego wyniku w procentach, jeden wiersz = jeden wynik
    scores = model.score_matrix(match)[0]
    scores = 100 * scores / scores.sum()
    goals_h, goals_a = np.indices(scores.shape)
    return pd.DataFrame({"Gospodarz": goals_h.ravel(), "Gość": goals_a.ravel(), "Szansa": scores.ravel()})


def forecast_table(model, fixtures: pd.DataFrame) -> pd.DataFrame:
    # jeden wiersz na mecz: szanse, oczekiwane gole, najczęstszy wynik i czas zapisu
    goals_h, goals_a = model.expected_goals(fixtures)
    best = [score_table(model, fixtures.iloc[[i]]).nlargest(1, "Szansa").iloc[0] for i in range(len(fixtures))]
    return pd.concat([
        fixtures[["Date", "HomeTeam", "AwayTeam"]],
        model.predict_proba(fixtures).round(4),
        pd.DataFrame({"GoalsH": goals_h.round(2), "GoalsA": goals_a.round(2),
                      "BestScore": [f"{b['Gospodarz']:.0f}:{b['Gość']:.0f}" for b in best],
                      "Saved": pd.Timestamp.now().floor("s")}, index=fixtures.index)], axis=1)


# ---------- wykresy ----------

def result_bar(proba, height: int) -> str:
    # pasek podzielony na wygraną gospodarza, remis i wygraną gościa (HTML)
    parts = "".join(f'<div style="width:{x}%; background:{color}">{pl(x, 0)}%</div>'
                    for x, color in zip(proba, [HOME, DRAW, AWAY]))
    return (f'<div style="display:flex; height:{height}px; line-height:{height}px; color:white; font-weight:600; '
            f'text-align:center; border-radius:6px; overflow:hidden">{parts}</div>')


def score_heatmap(scores: pd.DataFrame, home: str, away: str) -> alt.LayerChart:
    shown = scores[(scores["Gospodarz"] <= SHOWN_GOALS) & (scores["Gość"] <= SHOWN_GOALS)].copy()
    shown["Podpis"] = [pl(x, 1) for x in shown["Szansa"]]
    base = alt.Chart(shown).encode(
        x=alt.X("Gość:O", title=f"Gole: {away}", axis=alt.Axis(orient="top", labelAngle=0)),
        y=alt.Y("Gospodarz:O", title=f"Gole: {home}"))
    cells = base.mark_rect(stroke="white").encode(
        color=alt.Color("Szansa:Q", scale=alt.Scale(range=["#f3f8fe", "#7ab1ee"]), legend=None))
    text = base.mark_text(color=INK, fontSize=13).encode(text="Podpis:N")
    return (cells + text).properties(height=380)


# ---------- dane i pasek boczny ----------

st.set_page_config(page_title="Prognozy Premier League", page_icon=":soccer:", layout="wide")

if not MATCHES_PATH.exists():
    st.error("Brak pliku data/processed/matches.parquet. Najpierw uruchom notebooks/03_cechy.ipynb.")
    st.stop()


def refresh() -> None:
    try:
        live.download()
        st.session_state["message"] = ("success", "Pobrano aktualne dane.")
    except (requests.RequestException, OSError) as error:
        st.session_state["message"] = ("error", f"Nie udało się pobrać danych: {error}")


if not live.SEASON_PATH.exists():
    with st.spinner("Pobieram wyniki trwającego sezonu..."):
        refresh()
if "message" in st.session_state:
    kind, message = st.session_state.pop("message")
    getattr(st, kind)(message)
if not live.SEASON_PATH.exists():
    st.stop()

matches = live.load_matches()
season = matches[matches["Season"] == live.SEASON]
fixtures = live.load_fixtures(matches)
teams = sorted(set(season["HomeTeam"]) | set(season["AwayTeam"]))
model = train(matches)


def save_all() -> None:
    try:
        count = live.save_forecasts(forecast_table(model, fixtures))
        text = f"Zapisano prognozy nowych meczów: {count}." if count else "Prognozy wszystkich tych meczów są już zapisane."
        st.session_state["message"] = ("success", text)
    except OSError as error:  # np. plik otwarty w Excelu
        st.session_state["message"] = ("error", f"Nie udało się zapisać pliku: {error}")


with st.sidebar:
    st.header("Dane")
    st.write(f"Mecze: {len(matches)}, w tym {len(season)} z sezonu {live.SEASON}")
    st.write(f"Ostatni mecz: {matches['Date'].max().date()}")
    st.write(f"Pobrano: {pd.Timestamp.fromtimestamp(live.SEASON_PATH.stat().st_mtime):%Y-%m-%d %H:%M}")
    st.button("Pobierz wyniki i terminarz", on_click=refresh, width="stretch",
              help="Pobiera z Football-Data nowe wyniki oraz listę najbliższych meczów z kursami. Model uczy się potem od nowa.")

    st.header("Model")
    st.write(f"Dixon-Coles, waga meczu spada o połowę co {HALF_LIFE} dni")
    try:
        quality = pd.read_csv(QUALITY_PATH, sep=";", decimal=",", encoding="utf-8-sig", index_col="Model")
        st.metric("RPS w teście (2022/23-2025/26)", pl(quality.loc["Dixon-Coles", "RPS"], 4))
        st.caption(f"Kursy bukmacherów: {pl(quality.loc['Kursy (AvgC)', 'RPS'], 4)}. Im niższy RPS, tym lepiej.")
    except (FileNotFoundError, KeyError):
        pass  # brak pliku z wynikami nie przeszkadza w prognozach

st.title("Prognozy meczów Premier League")
tab_next, tab_saved, tab_add, tab_teams, tab_season = st.tabs(
    ["Najbliższe mecze", "Zapisane prognozy", "Dopisz mecz", "Drużyny", f"Sezon {live.SEASON}"])


# ---------- 1. najbliższe mecze, a po kliknięciu prognoza wybranego ----------

def choose(home=None, away=None) -> None:
    # zapamiętuje kliknięty mecz; bez drużyn wraca do listy
    st.session_state["chosen"] = (home, away) if home else None


def show_list() -> None:
    if fixtures.empty:
        st.info("Football-Data nie podaje teraz najbliższych meczów. Kliknij \"Pobierz wyniki i terminarz\" albo wybierz drużyny niżej.")
    else:
        st.caption("Kliknij mecz, żeby zobaczyć prognozę. Paski: wygrana gospodarza, remis, wygrana gościa.")
        table = 100 * model.predict_proba(fixtures)
        for day, group in fixtures.groupby(fixtures["Date"].dt.normalize()):
            st.subheader(f"{DAYS[day.weekday()]}, {day:%d.%m.%Y}")
            for i, row in group.iterrows():
                time, name, bar = st.columns([1, 4, 6], vertical_alignment="center")
                time.write(f"{row['Date']:%H:%M}")
                name.button(f"{row['HomeTeam']} - {row['AwayTeam']}", key=f"match-{i}", width="stretch",
                            on_click=choose, args=(row["HomeTeam"], row["AwayTeam"]))
                bar.html(result_bar(table.loc[i], 30))
        st.button("Zapisz prognozy", on_click=save_all, type="primary",
                  help="Zapisuje prognozy wszystkich meczów z listy. Po meczach porównasz je z wynikami w zakładce Zapisane prognozy.")

    with st.expander("Meczu nie ma na liście?", expanded=fixtures.empty):
        left, right, button = st.columns([3, 3, 2], vertical_alignment="bottom")
        home = left.selectbox("Gospodarz", teams, key="other_home")
        away = right.selectbox("Gość", teams, index=1, key="other_away")
        button.button("Pokaż prognozę", on_click=choose, args=(home, away), disabled=home == away, width="stretch")


def show_match(home: str, away: str) -> None:
    st.button("Wróć do listy meczów", on_click=choose)
    row = fixtures[(fixtures["HomeTeam"] == home) & (fixtures["AwayTeam"] == away)]
    st.header(f"{home} - {away}")
    if len(row):
        start = row["Date"].iloc[0]
        st.write(f"{DAYS[start.weekday()]}, {start:%d.%m.%Y, %H:%M}")
    if ((season["HomeTeam"] == home) & (season["AwayTeam"] == away)).any():
        st.warning("Ten mecz już się odbył i model zna jego wynik, więc to nie jest prawdziwa prognoza.")

    match = pd.DataFrame({"HomeTeam": [home], "AwayTeam": [away]})
    proba = 100 * model.predict_proba(match).iloc[0]
    goals_h, goals_a = (goals[0] for goals in model.expected_goals(match))
    scores = score_table(model, match)

    for column, label, chance in zip(st.columns(3), [f"Wygrana: {home}", "Remis", f"Wygrana: {away}"], proba):
        column.metric(label, f"{pl(chance, 1)}%")
    st.html(result_bar(proba, 36))

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Szansa każdego wyniku [%]")
        st.altair_chart(score_heatmap(scores, home, away), width="stretch")
    with right:
        st.subheader("Oczekiwane gole")
        c1, c2 = st.columns(2)
        c1.metric(home, pl(goals_h))
        c2.metric(away, pl(goals_a))

        st.subheader("Najczęstsze wyniki")
        top = scores.nlargest(5, "Szansa")
        st.dataframe(pd.DataFrame({"Wynik": [f"{h}:{a}" for h, a in zip(top["Gospodarz"], top["Gość"])],
                                   "Szansa [%]": [pl(x, 1) for x in top["Szansa"]]}), hide_index=True, width="stretch")

    st.subheader("Porównanie z kursami bukmachera")
    known = len(row) > 0 and row[live.CURRENT].notna().all(axis=None)
    if known:
        st.caption("Wpisane są średnie kursy z Football-Data. Można je zmienić.")
    else:
        st.caption("Football-Data nie podaje kursów na ten mecz. Można je wpisać ręcznie.")
    values = row[live.CURRENT].iloc[0].tolist() if known else [None] * 3
    odds = [column.number_input(f"Kurs: {label}", min_value=1.01, value=value, step=0.05, key=f"{label}-{home}-{away}")
            for column, label, value in zip(st.columns(3), ["1", "X", "2"], values)]
    if all(odds):
        market = 100 * odds_proba(pd.DataFrame([odds], columns=live.CURRENT), live.CURRENT).iloc[0]
        st.dataframe(pd.DataFrame({"Wynik": [f"Wygrana: {home}", "Remis", f"Wygrana: {away}"],
                                   "Model [%]": [pl(x, 1) for x in proba], "Kursy [%]": [pl(x, 1) for x in market],
                                   "Różnica [pkt proc.]": [f"{x:+.1f}".replace(".", ",") for x in proba - market]}),
                     hide_index=True, width="stretch")
        st.caption("Szanse z kursów po usunięciu marży bukmachera. W teście kursy były dokładniejsze od modelu.")
    st.caption("Model zna tylko daty i wyniki meczów ligowych. Nie wie o kontuzjach, składach ani pucharach.")


with tab_next:
    if st.session_state.get("chosen"):
        show_match(*st.session_state["chosen"])
    else:
        show_list()


# ---------- 2. zapisane prognozy i wyniki ----------

with tab_saved:
    forecasts = live.load_forecasts()
    if forecasts.empty:
        st.info("Nie ma jeszcze zapisanych prognoz. Kliknij \"Zapisz prognozy\" pod listą najbliższych meczów.")
    else:
        table = forecasts.merge(season[["HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"] + live.CLOSING],
                                on=["HomeTeam", "AwayTeam"], how="left").sort_values("Date", kind="stable")
        done = table[table["FTR"].notna()]                       # mecze, które mają już wynik
        compared = done[done[live.CLOSING].notna().all(axis=1)]  # i kursy zamknięcia
        PROBA = ["pH", "pD", "pA"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mecze z wynikiem", f"{len(done)} z {len(table)}")
        if len(done):
            c2.metric("Trafione", int(hits(done[PROBA], done["FTR"]).sum()))
        if len(compared):
            c3.metric("RPS modelu", pl(rps(compared, compared["FTR"]).mean(), 4))
            c4.metric("RPS kursów", pl(rps(odds_proba(compared), compared["FTR"]).mean(), 4))

        score = [f"{h:.0f}:{a:.0f}" if pd.notna(h) else "" for h, a in zip(table["FTHG"], table["FTAG"])]
        hit = hits(done[PROBA], done["FTR"]).map({1: "tak", 0: "nie"}).astype(object).reindex(table.index, fill_value="")
        error = rps(done, done["FTR"]).map(lambda x: pl(x, 3)).astype(object).reindex(table.index, fill_value="")
        shown = (100 * table[PROBA]).round(0)
        st.dataframe(pd.DataFrame({
            "Mecz": table["Date"].dt.strftime("%Y-%m-%d %H:%M"), "Gospodarz": table["HomeTeam"], "Gość": table["AwayTeam"],
            "1 [%]": shown["pH"], "X [%]": shown["pD"], "2 [%]": shown["pA"], "Najczęstszy wynik": table["BestScore"],
            "Wynik": score, "Trafiony": hit, "RPS": error,
            "Zapisano": table["Saved"].dt.strftime("%Y-%m-%d %H:%M"),
            "Przed meczem": np.where(table["Saved"] < table["Date"], "tak", "nie"),
        }), hide_index=True, width="stretch")
        st.caption("Raz zapisana prognoza się nie zmienia. Trafiony: wynik z najwyższą szansą się sprawdził. "
                   "RPS modelu i kursów na górze jest liczony na tych samych meczach, z kursów zamknięcia.")


# ---------- 3. dopisywanie meczów ----------

with tab_add:
    st.write("Football-Data dodaje wyniki z opóźnieniem. Tutaj można dopisać mecz od razu, a model nauczy się od nowa.")
    with st.form("add", clear_on_submit=True):
        c1, c2, c3, c4, c5 = st.columns([2, 3, 1, 1, 3])
        date = c1.date_input("Data")
        new_home = c2.selectbox("Gospodarz", teams, key="new_home")
        new_goals_h = c3.number_input("Gole", 0, 15, key="new_goals_h")
        new_goals_a = c4.number_input("Gole", 0, 15, key="new_goals_a")
        new_away = c5.selectbox("Gość", teams, index=1, key="new_away")
        if st.form_submit_button("Dopisz mecz", type="primary"):
            try:
                live.add_match(date, new_home, new_away, new_goals_h, new_goals_a)
                st.session_state["message"] = ("success", f"Dopisano: {new_home} - {new_away} {new_goals_h}:{new_goals_a}")
                st.rerun()
            except ValueError as error:
                st.error(str(error))

    manual = live.load_manual()
    if len(manual):
        st.subheader("Dopisane mecze")
        for i, row in manual.iterrows():
            c1, c2 = st.columns([5, 1])
            c1.write(f"{row['Date'].date()}  {row['HomeTeam']} - {row['AwayTeam']}  {row['FTHG']}:{row['FTAG']}")
            if c2.button("Usuń", key=f"delete-{row['HomeTeam']}-{row['AwayTeam']}"):
                live.save_manual(manual.drop(index=i))
                st.rerun()

    st.subheader("Ostatnie mecze w danych")
    last = season.iloc[::-1].head(20)
    st.dataframe(pd.DataFrame({"Data": last["Date"].dt.strftime("%Y-%m-%d"), "Gospodarz": last["HomeTeam"],
                               "Wynik": last["FTHG"].astype(str) + ":" + last["FTAG"].astype(str),
                               "Gość": last["AwayTeam"], "Źródło": last["Source"]}), hide_index=True, width="stretch")


# ---------- 4. siła drużyn ----------

with tab_teams:
    # każda drużyna gra z każdą u siebie i na wyjeździe, bierzemy średnią z tych 38 meczów
    pairs = pd.DataFrame([(h, a) for h in teams for a in teams if h != a], columns=["HomeTeam", "AwayTeam"])
    goals_h, goals_a = model.expected_goals(pairs)
    proba = model.predict_proba(pairs)
    both = pd.concat([
        pd.DataFrame({"Drużyna": pairs["HomeTeam"], "Strzela": goals_h, "Traci": goals_a, "Punkty": 3 * proba["pH"] + proba["pD"]}),
        pd.DataFrame({"Drużyna": pairs["AwayTeam"], "Strzela": goals_a, "Traci": goals_h, "Punkty": 3 * proba["pA"] + proba["pD"]})])
    strength = both.groupby("Drużyna").mean().sort_values("Punkty", ascending=False).reset_index()

    st.write("Czego model spodziewa się po każdej drużynie średnio w jednym meczu, gdyby teraz zagrała z każdą inną u siebie i na wyjeździe.")
    left, right = st.columns(2, gap="large")
    left.altair_chart(alt.Chart(strength).mark_bar(color=HOME).encode(
        x=alt.X("Punkty:Q", title="Oczekiwane punkty na mecz"),
        y=alt.Y("Drużyna:N", sort=None, title=None),
        tooltip=["Drużyna", alt.Tooltip("Punkty:Q", format=".2f")]).properties(height=560), width="stretch")
    right.dataframe(strength.assign(**{c: [pl(x) for x in strength[c]] for c in ["Strzela", "Traci", "Punkty"]}),
                    hide_index=True, width="stretch", height=740)


# ---------- 5. trwający sezon ----------

with tab_season:
    past = season_forecasts(matches)
    with_odds = season[live.CLOSING].notna().all(axis=1)
    market = odds_proba(season[with_odds])
    compared = season.index[with_odds]  # porównanie na tych samych meczach

    st.write("Prognozy liczone tak jak w pracy: przed każdym tygodniem model uczy się tylko na wcześniejszych meczach.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RPS modelu", pl(rps(past.loc[compared], season.loc[compared, "FTR"]).mean(), 4))
    c2.metric("RPS kursów", pl(rps(market, season.loc[compared, "FTR"]).mean(), 4))
    c3.metric("Trafienia modelu", f"{pl(100 * hits(past.loc[compared], season.loc[compared, 'FTR']).mean(), 1)}%")
    c4.metric("Trafienia kursów", f"{pl(100 * hits(market, season.loc[compared, 'FTR']).mean(), 1)}%")
    st.caption(f"Mecze: {len(compared)}. To za mało, żeby rozstrzygnąć, kto prognozuje lepiej. "
               "Ocena modelu w pracy opiera się na 1520 meczach z sezonów 2022/23-2025/26.")

    shown = (100 * past).round(0)
    hit = hits(past, season["FTR"]).map({1: "tak", 0: "nie"})
    st.dataframe(pd.DataFrame({
        "Data": season["Date"].dt.strftime("%Y-%m-%d"), "Gospodarz": season["HomeTeam"],
        "Wynik": season["FTHG"].astype(str) + ":" + season["FTAG"].astype(str), "Gość": season["AwayTeam"],
        "1 [%]": shown["pH"], "X [%]": shown["pD"], "2 [%]": shown["pA"], "Trafiony": hit,
    }).iloc[::-1], hide_index=True, width="stretch")
