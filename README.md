# System predykcji wyników meczów piłkarskich

Projekt realizowany w ramach pracy inżynierskiej: *System predykcji wyników meczów piłkarskich z wykorzystaniem metod uczenia maszynowego* (PJATK).

System przewiduje prawdopodobieństwa wyniku meczu angielskiej Premier League (zwycięstwo gospodarza, remis, zwycięstwo gościa) i porównuje je z prawdopodobieństwami wynikającymi z kursów bukmacherskich.

## Status

🚧 W trakcie realizacji.

| Etap | Moduł | Status |
|---|---|---|
| Pobranie danych z Football-Data.co.uk | `src/data.py` | gotowe |
| Pobranie xG z Understat | `src/understat.py` | w testach |
| Czyszczenie i łączenie danych | `src/clean.py` | planowane |
| Konstrukcja cech (forma, xG, Elo) | `src/features.py` | planowane |
| Modele: Poisson / Dixon-Coles, regresja logistyczna, XGBoost | `src/models.py` | planowane |
| Ewaluacja (RPS, log loss) i porównanie z kursami | `src/evaluate.py` | planowane |

## Dane

- [Football-Data.co.uk](https://www.football-data.co.uk/): wyniki, statystyki meczowe, kursy zamknięcia Pinnacle.
- [Understat](https://understat.com/): expected goals (xG, npxG), PPDA.
- Zakres: sezony 2014/15–2024/25. Sezon 2014/15 służy tylko do wyliczenia cech początkowych.

Surowe dane nie są przechowywane w repozytorium. Pobiera je kod do katalogu `data/raw/`.

## Struktura

```
data/raw/         pobrane pliki (poza repozytorium)
data/processed/   dane po czyszczeniu i cechy (poza repozytorium)
src/              moduły kolejnych etapów
notebooks/        analiza danych i wykresy
reports/          tabele i wykresy wynikowe
```

## Uruchomienie

```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_pobranie_danych.ipynb
```

Docelowo cały proces będzie uruchamiany jedną komendą (`python main.py`).
