# Ewolucja moralności sztucznego społeczeństwa

[![Testy](https://github.com/wiktoriakawa/ewolucja-moralnosci-praca-inzynierska/actions/workflows/testy.yml/badge.svg)](https://github.com/wiktoriakawa/ewolucja-moralnosci-praca-inzynierska/actions/workflows/testy.yml)

Projekt pracy inżynierskiej dotyczący symulacji ewolucji zachowań
prospołecznych i egoistycznych w populacji agentów.

Agenci żyją na dwuwymiarowej planszy, poruszają się, zbierają zasoby oraz
wchodzą ze sobą w interakcje. Ich zachowanie jest sterowane przez sieci
neuronowe kodowane w genomach. Selekcja i mutacja pozwalają obserwować zmiany
zachowań w kolejnych pokoleniach.

## Status projektu

Program umożliwia uruchamianie pojedynczych symulacji z terminala lub okna
graficznego oraz wykonywanie serii wariantów i ziaren z pliku TOML.
Model obsługuje sieć liniową lub sieć z warstwą ukrytą, wybór akcji przez
argmax lub softmax oraz selekcję progową lub rankingową.

Program zapisuje metadane do JSON, a pomiary pokoleń, agentów i opcjonalnie
dylematów do CSV. Obsługuje pomiar różnorodności genomów i sondę sieci.
Dla wybranych pokoleń może zapisać ruch i akcje agentów w animacji GIF.
Skrypty analityczne sprawdzają jakość i powtarzalność danych oraz tworzą
tabele i wykresy.

## Od czego zacząć

- [Instrukcja instalacji i pierwszego uruchomienia](docs/instalacja.md)
- [Podręcznik użytkownika](docs/podrecznik.md)
- [Instrukcje analizy wyników](analiza/README.md)

Polecenia w README wykonuj z katalogu głównego repozytorium i używaj
interpretera ze środowiska `.venv` utworzonego podczas instalacji.

## Wymagania

- Python 3.12 lub nowszy;
- Tkinter do uruchomienia okna programu;
- NumPy;
- pandas do kontroli jakości i analizy danych;
- Matplotlib do tworzenia wykresów;
- Pillow do zapisu animacji GIF;
- pytest do uruchamiania testów.

Projekt został lokalnie sprawdzony z użyciem:

- Python 3.13.2 i 3.14.5;
- NumPy 2.5.4;
- pandas 3.1.0;
- Matplotlib 3.11.2;
- Pillow 13.0.0;
- pytest 9.1.1.

## Uruchamianie symulacji

Można uruchamiać pojedyncze przebiegi w oknie lub terminalu, a serie
wariantów i ziaren z terminala. Opis obsługi, parametrów konfiguracji,
zapisu wyników oraz animacji znajduje się w
[podręczniku użytkownika](docs/podrecznik.md).

Ustawienia referencyjne znajdują się w
[`konfiguracje/referencyjna_km4.toml`](konfiguracje/referencyjna_km4.toml).
Przykładowe definicje serii są w katalogach
[`konfiguracje/kalibracja/`](konfiguracje/kalibracja/) oraz
[`konfiguracje/eksperymenty/`](konfiguracje/eksperymenty/).

## Analiza wyników

Katalog `analiza` zawiera kontrolę jakości pojedynczego przebiegu,
eksplorację danych pilotażowych, analizę serii kalibracyjnych K1–K4 oraz
analizę opłacalności kradzieży i ciągów dylematów oraz analizę eksperymentów
wstępnych i docelowych. Instrukcje uruchomienia
i opis tworzonych plików znajdują się w pliku
[`analiza/README.md`](analiza/README.md).

## Uruchamianie testów

Polecenia uruchomienia testów lokalnie podaje
[instrukcja instalacji](docs/instalacja.md).

Pełny zestaw testów jest również uruchamiany automatycznie przez GitHub Actions
dla pull requestów do `main` i po każdym pushu do `main`. Workflow sprawdza
projekt na Pythonie 3.12 oraz 3.14; można go też uruchomić ręcznie z zakładki
**Actions** na GitHubie.

### Pokrycie kodu testami

Pomiar pokrycia wymaga dodatkowego pakietu `pytest-cov` (nie ma go w
`requirements.txt`, bo nie jest potrzebny do uruchamiania symulacji):

```bash
python -m pip install pytest-cov
PYTHONPATH=src python -m pytest -q --cov=moralnosc --cov-report=term-missing
```

Kolumna `Miss` wskazuje linie, których żaden test nie wykonał.

W [weryfikacji KM4](docs/weryfikacja-km4.md) zebrano wyniki testów
powtarzalności, walidacji konfiguracji, przerwania zapisu i odczytu danych.
Instrukcja pomiaru na komputerze wydziałowym i scenariusze NF-01 są opisane
w [teście odbiorczym konfiguracji KM4](analiza/README.md#test-odbiorczy-konfiguracji-km4).

## Struktura repozytorium

```text
src/moralnosc/
├── __init__.py
├── __main__.py      # interfejs uruchamiania przebiegów i serii z TOML
├── stan.py          # struktura stanu symulacji i wspólne stałe
├── srodowisko.py    # plansza, zasoby pól, odrost i zbieranie
├── populacja.py     # rozmieszczanie, ruch i obserwacje agentów
├── siec.py          # sieć neuronowa i wybór akcji
├── ewolucja.py      # pokolenie zerowe, kwalifikacja, mutacja, nowe pokolenie
├── konfiguracja.py  # wczytywanie i pełna walidacja pliku TOML
├── seria.py         # definicja i wykonywanie serii wariantów oraz ziaren
├── interakcje.py    # dzielenie, kradzież i metabolizm
├── petla.py         # akcje, kroki, pokolenia i pełny przebieg symulacji
├── pomiar.py        # rejestrowanie pomiarów jednego pokolenia
├── sonda.py         # pomiar skłonności sieci agentów w ustalonych sytuacjach
├── animacja.py      # zapis GIF-ów dla wybranych pokoleń
├── gui.py           # formularz konfiguracji i uruchamiania symulacji
├── podsumowanie.py  # miary przebiegu wyświetlane w GUI i kopiowanie wyników
└── zapis.py         # konfiguracja JSON i przyrostowy zapis wyników CSV

konfiguracje/
├── bazowa.toml        # bazowa konfiguracja modelu
├── referencyjna.toml  # konfiguracja referencyjna KM3
├── referencyjna_km4.toml  # konfiguracja referencyjna KM4
├── kalibracja/         # definicje serii kalibracyjnych
├── km4/               # serie odtwarzające pilotaż i badanie wrażliwości KM4
├── km5/               # test odbiorczy i scenariusze NF-01
├── eksperymenty/      # definicje i plan eksperymentów
├── generuj_pilotaz.py # generowanie konfiguracji P1–P3
└── pilotaz/           # konfiguracje przebiegów pilotażowych

analiza/
├── jakosc.py                 # kontrola jakości i analiza pojedynczego przebiegu
├── eksploracja.py            # eksploracja wyników całego pilotażu
├── kalibracja.py             # analiza serii kalibracyjnych K1–K4
├── oplacalnosc_kradziezy.py  # opłacalność kradzieży i ciągi dylematów w pilotażu
├── weryfikacja.py            # test odbiorczy konfiguracji referencyjnej
├── eksperymenty_wstepne.py   # analiza eksperymentów wstępnych KM4
├── zgodnosc_pilotazu.py      # porównanie wyników z archiwum pilotażu
├── eksperymenty_docelowe.py  # analiza serii eksperymentów docelowych
├── konfiguracje_sieci.py     # porównanie konfiguracji sieci neuronowej
├── stabilnosc.py             # wrażliwość wniosków na a i D_min
├── pchanie_sciany.py         # analiza ruchów zablokowanych
├── test_*.py                 # testy skryptów analizy
└── README.md                 # instrukcja uruchamiania analizy

tests/
├── pomocnicze.py    # sprawdzanie niezmienników stanu
└── test_<moduł>.py  # testy jednostkowe i integracyjne

docs/               # instrukcja instalacji, podręcznik i dokumentacja weryfikacji
uruchom_gui.cmd     # uruchamianie okna w Windows
uruchom_gui.command # uruchamianie okna w macOS
uruchom_gui.desktop # skrót do uruchomienia okna w Linuksie
```

## Konwencje

- Współrzędne mają postać `(wiersz, kolumna)`.
- Plansza ma kształt `H × W`.
- Kierunki są kodowane jako: `0` — północ, `1` — wschód, `2` — południe,
  `3` — zachód.
- Nazwy techniczne w kodzie są zapisywane po polsku bez znaków
  diakrytycznych.
- Komentarze i dokumentacja są zapisywane poprawną polszczyzną.
- Funkcje wykonujące losowania otrzymują jawnie obiekt
  `numpy.random.Generator`.
- Stan planszy i populacji jest przechowywany w tablicach NumPy.

## Zasady wprowadzania zmian

- Każdy moduł powstaje na osobnej gałęzi i trafia do osobnego pull requestu.
- Pull request jest przeglądany przez drugą osobę przed scaleniem.
- Przed scaleniem wszystkie testy dotyczące zmiany muszą przechodzić.
- Zmiany nie są wprowadzane bezpośrednio do gałęzi `main`.
- Pull request powinien dotyczyć jednego spójnego zagadnienia.

## Autorzy

- Wiktoria Kawa
- Wojciech Łukaszyk

Projekt powstaje w ramach pracy inżynierskiej na Wydziale Matematyki i Nauk
Informacyjnych Politechniki Warszawskiej.
