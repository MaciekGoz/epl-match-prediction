# System predykcji wyników meczów piłkarskich

Projekt realizowany w ramach pracy inżynierskiej: *System predykcji wyników meczów piłkarskich z wykorzystaniem metod uczenia maszynowego* (PJATK).

System przewiduje prawdopodobieństwa wyniku meczu angielskiej Premier League (zwycięstwo gospodarza, remis, zwycięstwo gościa) i porównuje je z prawdopodobieństwami wynikającymi z kursów bukmacherskich.

## Status

W trakcie realizacji.

| Etap | Moduł | Status |
|---|---|---|
| Pobranie danych z Football-Data.co.uk | `src/data.py` | gotowe |
| Scraper xG z Understat (przez archiwum internetu) | `src/understat.py` | gotowe |
| Czyszczenie i łączenie danych | `src/clean.py` | planowane |
| Konstrukcja cech (forma, xG, Elo) | `src/features.py` | planowane |
| Modele: Poisson / Dixon-Coles, regresja logistyczna, XGBoost | `src/models.py` | planowane |
| Ewaluacja (RPS, log loss) i porównanie z kursami | `src/evaluate.py` | planowane |

## Dane

- [Football-Data.co.uk](https://www.football-data.co.uk/): wyniki, statystyki meczowe (strzały, rzuty rożne, faule, kartki), kursy zamknięcia Pinnacle i średnie kursy zamknięcia rynku.
- [Understat](https://understat.com/): drużynowe statystyki meczowe - xG, npxG, xPts, PPDA, Deep.
- Zakres: sezony 2014/15 - 2025/26 (4560 meczów). Sezon 2014/15 służy do wyliczenia cech początkowych.

### Understat i archiwum internetu

Od listopada 2026 serwis understat.com jest niedostępny. Dane pobierane są z kopii zarchiwizowanych przed awarią w [Wayback Machine](https://web.archive.org/):

1. Indeks archiwum (CDX API) zwraca listę kopii danego adresu sprzed awarii.
2. Scraper próbuje najpierw kopii wewnętrznego zapytania `getLeagueData` (JSON), a potem kopii strony ligi, w której dane są zapisane w kodzie strony.
3. Kopia jest przyjmowana tylko wtedy, gdy zawiera komplet 380 rozegranych meczów sezonu.
4. Pochodzenie każdego sezonu (data kopii, adres, metoda) zapisywane jest w `data/raw/understat/sources.csv`.

Kontrola po połączeniu obu źródeł: 0 z 4560 meczów bez xG, 0 meczów z różnym wynikiem, 0 meczów z różną datą.

Surowe dane nie są przechowywane w repozytorium. Pobiera je kod do katalogu `data/raw/`.

## Struktura

```
data/raw/             pobrane pliki CSV Football-Data (poza repozytorium)
data/raw/understat/   pobrane dane Understat i sources.csv (poza repozytorium)
data/processed/       dane po czyszczeniu i cechy (poza repozytorium)
src/                  moduły kolejnych etapów
notebooks/            analiza danych i wykresy
reports/              tabele i wykresy wynikowe
```

## Uruchomienie

```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_pobranie_danych.ipynb
```

Pierwsze uruchomienie pobiera dane (Understat przez archiwum: kilka minut). Kolejne korzystają z plików zapisanych na dysku.

Docelowo cały proces będzie uruchamiany jedną komendą (`python main.py`).
