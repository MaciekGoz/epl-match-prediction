# System predykcji wyników meczów piłkarskich

Projekt realizowany w ramach pracy inżynierskiej: *System predykcji wyników meczów piłkarskich z wykorzystaniem metod uczenia maszynowego* (PJATK).

System przewiduje prawdopodobieństwa wyniku meczu angielskiej Premier League (zwycięstwo gospodarza, remis, zwycięstwo gościa) i porównuje je z prawdopodobieństwami wynikającymi z kursów bukmacherskich.

## Status

W trakcie realizacji.

| Etap | Gdzie | Status |
|---|---|---|
| Pobranie danych z Football-Data.co.uk | `src/data.py` | gotowe |
| Scraper xG z Understat (przez archiwum internetu) | `src/understat.py` | gotowe |
| Czyszczenie i łączenie danych | `src/clean.py` | gotowe |
| Opis danych i eksploracyjna analiza danych | `notebooks/02_opis_i_eda.ipynb` | gotowe |
| Tworzenie cech (forma, xG, Elo, odpoczynek) | `src/features.py` | gotowe |
| Analiza cech i wybór okna formy | `notebooks/03_cechy.ipynb` | gotowe |
| Modele Poissona i Dixona-Colesa | `src/models.py` | gotowe |
| Przygotowanie do modelu i selekcja cech | `src/models.py` | gotowe |
| Regresja logistyczna | `src/models.py` | gotowe |
| Uczenie co tydzień i RPS | `src/evaluate.py` | gotowe |
| Dobór ustawień modeli na sezonach 2018/19 - 2021/22 | `notebooks/04_modele.ipynb` | gotowe |
| XGBoost | `src/models.py` | gotowe |
| Random Forest | `src/models.py` | gotowe |
| Ewaluacja na sezonach testowych i porównanie z kursami | `src/evaluate.py`, `notebooks/05_wyniki.ipynb` | gotowe |
| Aplikacja z prognozami meczów | `app.py`, `src/live.py` | gotowe |
| Uruchomienie całości jedną komendą | `main.py` | planowane |

## Dane

- [Football-Data.co.uk](https://www.football-data.co.uk/): wyniki, statystyki meczowe (strzały, rzuty rożne, faule, kartki), kursy zamknięcia Pinnacle i średnie kursy zamknięcia rynku.
- [Understat](https://understat.com/): drużynowe statystyki meczowe - xG, npxG, xPts, PPDA, Deep.
- Zakres: sezony 2014/15 - 2025/26 (4560 meczów). Sezon 2014/15 służy tylko do wyliczenia cech początkowych.

### Understat i archiwum internetu

Od listopada 2026 serwis understat.com jest niedostępny. Dane pobierane są z kopii zarchiwizowanych przed awarią w [Wayback Machine](https://web.archive.org/):

1. Indeks archiwum (CDX API) zwraca listę kopii danego adresu sprzed awarii.
2. Scraper próbuje najpierw kopii wewnętrznego zapytania `getLeagueData` (JSON), a potem kopii strony ligi, w której dane są zapisane w kodzie strony.
3. Kopia jest przyjmowana tylko wtedy, gdy zawiera komplet 380 rozegranych meczów sezonu.
4. Pochodzenie każdego sezonu (data kopii, adres, metoda) zapisywane jest w `data/raw/understat/sources.csv`.

Kontrola po połączeniu obu źródeł: 0 z 4560 meczów bez xG, 0 meczów z różnym wynikiem, 0 meczów z datą różniącą się o więcej niż 1 dzień (w 26 meczach data różni się o 1 dzień).

Surowe dane nie są przechowywane w repozytorium. Pobiera je kod do katalogu `data/raw/`.

## Cechy

Cecha meczu korzysta tylko z meczów rozegranych wcześniej. Każda powstaje w trzech wersjach: gospodarz (`_H`), gość (`_A`) i różnica (`_diff`), razem 75 kolumn, w tym 25 różnic.

| Grupa | Co zawiera |
|---|---|
| `form_*` | średnie z ostatnich 38 meczów ligowych drużyny i jej rywali: gole, xG, npxG, strzały, strzały celne, Deep, rzuty rożne, faule, żółte i czerwone kartki; do tego punkty, xPts i PPDA |
| `elo_*` | ocena siły drużyny przed meczem (start 1500, K = 20, bez przewagi boiska) |
| `rest_*` | dni od poprzedniego meczu ligowego, najwyżej 14 |

- Okno 38 meczów wybrano spośród 5, 10, 20, 38, 57 i 76 według RPS na sezonach 2018/19 - 2021/22.
- Beniaminek dostaje na start średnią ocenę Elo drużyn, które spadły. Jego forma jest liczona od czwartego meczu po awansie, bo wymaga co najmniej 3 wcześniejszych meczów.
- Funkcja `check_no_leakage` podmienia przyszłe wyniki i sprawdza, że cechy wcześniejszych meczów się nie zmieniają.
- Sezony 2022/23 - 2025/26 są zostawione na końcowy test. Wybory dotyczące cech i parametrów opierają się na danych do 2021/22.
- Kursy bukmacherskie nie są cechą, służą tylko do porównania.

## Struktura

```
data/raw/             pobrane pliki CSV Football-Data (poza repozytorium)
data/raw/understat/   pobrane dane Understat i sources.csv (poza repozytorium)
data/processed/       matches.parquet i features.parquet (poza repozytorium)
app.py                aplikacja Streamlit z prognozami
src/                  moduły kolejnych etapów
notebooks/            analiza danych, cech i modeli
reports/              tabele i wykresy: opis_* (dane), eda_* (EDA), cechy_* (cechy), modele_* (modele), wyniki_* (test)
```

## Uruchomienie

```bash
pip install -r requirements.txt
jupyter notebook
```

Notebooki z katalogu `notebooks/` uruchamia się po kolei:

1. `01_pobranie_danych.ipynb` - pobiera dane. Pierwsze uruchomienie trwa kilka minut (archiwum internetu), kolejne korzystają z plików na dysku.
2. `02_opis_i_eda.ipynb` - opis danych i EDA. Wymaga pliku `matches.parquet`, który tworzy komenda `python -m src.clean`.
3. `03_cechy.ipynb` - buduje `matches.parquet` i `features.parquet`, sprawdza i opisuje cechy.
4. `04_modele.ipynb` - modele Poissona i Dixona-Colesa, regresja logistyczna, XGBoost, Random Forest, dobór ustawień i porównanie modeli na sezonach walidacyjnych. Całość liczy się ok. 3 godzin, najdłużej dobór ustawień XGBoosta (limit czasu `TIME_LIMIT` w części 5.1) i lasu (część 6.1).
5. `05_wyniki.ipynb` - wyniki na sezonach testowych 2022/23 - 2025/26: porównanie modeli i kursów, hipotezy, macierze pomyłek, kalibracja, wybrane cechy, faworyci. Liczy się kilka minut.

Docelowo cały proces będzie uruchamiany jedną komendą (`python main.py`).

## Aplikacja

```bash
streamlit run app.py
```

Aplikacja pokazuje prognozy meczów trwającego sezonu 2026/27: szanse wyniku, tabelę dokładnych wyników, siłę drużyn i porównanie z kursami. Korzysta z modelu Dixona-Colesa, bo potrzebuje on tylko dat, drużyn i goli (Understat jest niedostępny, a xG z innego źródła pochodziłoby z innego modelu). Wyniki pobiera z Football-Data, można je też dopisać ręcznie. Prognozy można zapisać przed meczami do `reports/aplikacja_prognozy.csv` i porównać z wynikami. Wymaga pliku `matches.parquet` i nie zmienia danych, na których opiera się ewaluacja.
