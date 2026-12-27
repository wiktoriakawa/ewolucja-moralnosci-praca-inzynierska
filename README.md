# Ewolucja moralności sztucznego społeczeństwa

[![Testy](https://github.com/wiktoriakawa/ewolucja-moralnosci-praca-inzynierska/actions/workflows/testy.yml/badge.svg)](https://github.com/wiktoriakawa/ewolucja-moralnosci-praca-inzynierska/actions/workflows/testy.yml)

Projekt pracy inżynierskiej dotyczący symulacji ewolucji zachowań
prospołecznych i egoistycznych w populacji agentów.

Agenci żyją na dwuwymiarowej planszy, poruszają się, zbierają zasoby oraz
wchodzą ze sobą w interakcje. Ich zachowanie jest sterowane przez sieci
neuronowe kodowane w genomach. Selekcja i mutacja pozwalają obserwować zmiany
zachowań w kolejnych pokoleniach.

## Status projektu

Projekt znajduje się na etapie przygotowania kamienia milowego KM3,
obejmującego rozwój modelu i kalibrację jego parametrów.

Obecnie zaimplementowane są:

- reprezentacja stanu symulacji;
- plansza, odrost i zbieranie zasobów;
- rozmieszczanie, ruch i obserwacje agentów;
- liniowa sieć neuronowa i wybór akcji (argmax albo softmax);
- ewolucja: pokolenie zerowe, kwalifikacja, mutacja i nowe pokolenie;
- wczytywanie konfiguracji z pliku TOML;
- dzielenie się zasobami, kradzież i metabolizm;
- pojedynczy krok i przebieg wielu pokoleń;
- rejestrowanie dylematów, akcji i śmierci agentów;
- zapis konfiguracji i metadanych do JSON;
- przyrostowy zapis wyników do plików CSV;
- konfiguracje przebiegów pilotażowych;
- uruchamianie przebiegu jednym poleceniem ze ścieżką do konfiguracji;
- kontrola jakości danych i sprawdzanie powtarzalności przebiegów;
- podstawowa analiza wyników i eksploracja danych pilotażowych;
- automatyczne tworzenie tabel i wykresów;
- testy jednostkowe i integracyjne powyższych elementów.

Najważniejsze elementy planowane w KM3:

- rozszerzenie walidacji konfiguracji;
- uruchamianie serii przebiegów;
- rozbudowa sieci neuronowej i pomiarów;
- kalibracja parametrów modelu.

## Wymagania

- Python 3.12 lub nowszy;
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

## Przygotowanie środowiska

### Windows PowerShell

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Zmiana polityki wykonywania dotyczy tylko bieżącego okna PowerShell i przestaje
obowiązywać po jego zamknięciu.

### Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Uruchamianie symulacji w oknie

Po przygotowaniu środowiska `.venv` otwórz dwuklikiem plik startowy
w katalogu głównym repozytorium:

- **Windows** — `uruchom_gui.cmd`.
- **macOS** — `uruchom_gui.command`.
- **Linux** — `uruchom_gui.desktop`. Jeśli menedżer plików wymaga zaufania
  do skrótu, wybierz **Zezwól na uruchamianie** lub odpowiednik tej opcji.
  Obsługa skrótów `.desktop` zależy od środowiska graficznego.

Możesz też uruchomić GUI z terminala w katalogu głównym repozytorium.

```powershell
# Windows PowerShell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m moralnosc.gui
```

```bash
# macOS i Linux
PYTHONPATH=src .venv/bin/python -m moralnosc.gui
```

Na macOS i Linuksie potrzebny jest Python z obsługą Tkintera.
Możesz to sprawdzić poleceniem `.venv/bin/python -m tkinter`.

Okno startuje z konfiguracją referencyjną KM4. Najczęściej zmieniane parametry są
na karcie **Podstawowe**, a ustawienia sieci, selekcji i kosztów znajdziesz
na karcie **Zaawansowane**.

Aby zapisać animacje, zaznacz **Zapisuj animacje GIF** i podaj numery
pokoleń oddzielone przecinkiem lub spacją, np. `0, 10, 49`. Numeracja
zaczyna się od zera. Przycisk **Uruchom** zapisuje konfigurację
i uruchamia symulację w tle. Każdy przebieg dostaje osobny folder
w `wyniki/gui/` z plikiem `przebieg.toml`, logiem i podfolderem `dane/`.
Z okna można otworzyć folder wyników albo wybrać utworzony GIF.
W Linuksie przyciski otwierania korzystają z `xdg-open`.
Szczegóły dylematów (`dylematy.csv`) są domyślnie wyłączone w GUI.

Po zakończeniu przebiegu okno przechodzi na kartę **Wyniki**. Są na niej
cztery liczby z ostatnich 10 pokoleń: średnia liczba żywych na końcu
pokolenia, udział dzieleń, udział kradzieży i moralność populacji `M_pop`.
Udziały i `M_pop` liczone są z sum `S`, `K` i `D` w tych pokoleniach, tak
jak w analizie serii. Liczą wybory agentów, także nieudane próby, a liczniki
na GIF-ie pokazują tylko udane dary i kradzieże. Po wymarciu karta podaje
pokolenie, w którym populacja wymarła. Obok widać podgląd zapisanego GIF-a.
Przycisk **Zapisz CSV…** kopiuje `pokolenia.csv`, `agenci.csv`, `konfiguracja.json`
oraz, jeśli był zapisany, `dylematy.csv` do wybranego folderu. Przed
nadpisaniem istniejących plików okno pyta o zgodę. Jeśli w folderze jest
`dylematy.csv` z innego przebiegu, okno prosi o wybranie innego.

## Uruchamianie przebiegu

Program przyjmuje ścieżkę do pliku konfiguracyjnego TOML. Katalog wyników
jest określony przez klucz `zapis.katalog` w tej konfiguracji.

Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m moralnosc przebieg konfiguracje/pilotaz/P1_z101.toml
```

Linux:

```bash
PYTHONPATH=src python -m moralnosc przebieg konfiguracje/pilotaz/P1_z101.toml
```

Po zakończeniu powstają plik `konfiguracja.json` oraz pliki
`pokolenia.csv`, `agenci.csv` i `dylematy.csv`.

Jeśli w katalogu są już wyniki, `przebieg` zatrzymuje się przed zapisem.
Użyj `--nadpisz`, aby zastąpić pliki wynikowe tego przebiegu, w tym
wcześniejsze animacje `pokolenie_*.gif`. Pozostałe pliki w katalogu
wyników są zachowywane. W terminalu widać numer zakończonego pokolenia.
Przerwanie przez `Ctrl+C` kończy się krótkim komunikatem i kodem `130`.

Opcja `zapis.dylematy` jest domyślnie ustawiona na `true`. Ustawienie
`dylematy = false` w sekcji `[zapis]` wyłącza szczegółowy plik `dylematy.csv`.
Liczniki dylematów i pozostałe dane w `pokolenia.csv` oraz `agenci.csv`
pozostają takie same. Dla całej serii można ustawić
`"zapis.dylematy" = false` w `[stale]`. Przy wyłączonym zapisie wybierz
katalog wyników, w którym nie ma starego `dylematy.csv`.

### Dzielenie i kradzież

Opcjonalny parametr `koszty.k_dar` jest liczbą zmiennoprzecinkową większą
lub równą `1.0`. Domyślnie wynosi `1.0`. Przy udanym dzieleniu dawca oddaje
`koszty.s`, a odbiorca dostaje `k_dar * s`. Na przykład przy `s = 2.0`
i `k_dar = 2.0` dawca traci 2 jednostki, a odbiorca zyskuje 4.
W próbach z `k_dar >= 4.0` obserwowano duży wzrost zasobów agentów.
Model nie nakłada na te zasoby górnego limitu.

- W `dylematy.csv` przy udanym dzieleniu `kwota` oznacza wartość oddaną
  przez dawcę, a `kwota_otrzymana` wartość otrzymaną przez odbiorcę.
  Przy kradzieży obie kolumny zawierają rzeczywiście przeniesioną kwotę.
  Przy akcjach bez transferu między agentami `kwota_otrzymana` wynosi `0.0`.
- W `agenci.csv` `wartosc_przekazanych_darow` sumuje zasoby oddane przez
  agenta, a `wartosc_otrzymanych_darow` sumuje zasoby, które otrzymał
  po uwzględnieniu mnożnika. Sumy obejmują także udane dary poza dylematami.

Parametr `koszty.p` określa prawdopodobieństwo powodzenia kradzieży.
Dopuszczalny zakres to `0.0 <= p <= 1.0`. Przy `p = 0.0` każda prawidłowa
próba kończy się porażką, ale sprawca nadal ponosi koszt `c_k`.
Jeżeli oczekiwany zysk z kradzieży pełnej kwoty jest niedodatni
(`p * x - c_k <= 0`), walidacja zgłasza ostrzeżenie i pozwala uruchomić
przebieg.

### Selekcja rodziców

Klucz `ewolucja.selekcja` wybiera regułę kwalifikacji do rozrodu:

- `"prog"` (domyślnie, reguła z KM3) – rodzicami są żywi agenci z zasobami
  co najmniej `ewolucja.T`. Gdy nikt nie osiągnie progu, rodzicami są
  wszyscy żywi (wariant awaryjny).
- `"top"` – rodzicami są żywi agenci z górnych `q · N` zasobów, gdzie
  `ewolucja.q` (`0 < q <= 1`) to udział rodziców, a `N = populacja.N`.
  Liczba rodziców to `max(1, round(q · N))`; agenci z remisem na granicy
  wchodzą wszyscy, a gdy żywych jest mniej – rodzicami są wszyscy żywi.
  W tym trybie nie ma wariantu awaryjnego, a `ewolucja.T` jest ignorowane.

Przy `"top"` kolumna `kwalifikacja` w `agenci.csv` oznacza „w górnych
`q · N`”. Kontrola jakości sprawdza obie reguły.

### Skale wejść sieci

Zasoby na wejściach sieci są dzielone przez skale z sekcji `[obserwacje]`:

- `skala_pol` – zasoby pola pod agentem i pola przed nim;
- `skala_agentow` – własne zasoby agenta i zasoby sąsiada.

Obie są opcjonalne i domyślnie równe `obserwacje.skala` (a ta domyślnie
`zasoby.c_max`), więc starsze konfiguracje działają jak dawniej. Gdy obie
są podane, `skala` służy tylko jako ich wartość domyślna. Przy wspólnej
skali 50 zasoby pola dawały wejście najwyżej 0,1, a własne zasoby około 1;
w konfiguracji KM4 używamy `skala_pol = 5.0` (c_max) i
`skala_agentow = 50.0` (E0). Obecność sąsiada pozostaje wejściem 0/1.

### Sonda sieci

Na początku każdego pokolenia sonda ocenia sieci wszystkich agentów w 18
standardowych sytuacjach dylematu oraz w 12 sytuacjach bez sąsiada. Używa
skal i trybu wyboru akcji danego przebiegu. W `softmax` uśrednia
prawdopodobieństwa, a w `argmax` przypisuje 1 wybranej akcji i 0 pozostałym.
Sonda nie zużywa losowań i działa również z `zapis.dylematy = false`.

- `agenci.csv` zawiera `s_dziel` i `s_kradnij`, czyli średnie skłonności
  danego agenta do dzielenia i kradzieży w sytuacjach dylematu.
- `pokolenia.csv` zawiera średnie populacji: `s_dziel`, `s_kradnij`,
  `s_zbierz` i `s_ruch` w dylemacie oraz `sam_zbierz` i `sam_ruch` bez
  sąsiada. Warianty `sam_zbierz_puste`, `sam_ruch_puste`, `sam_zbierz_pelne`
  i `sam_ruch_pelne` rozdzielają sytuacje bez sąsiada według zasobów pola
  **pod** agentem (odpowiednio 0 lub 3 jednostki w sytuacjach sondy).
  Miary ruchu sumują prawdopodobieństwa czterech kierunków.

Sonda uzupełnia współczynnik moralności `M`, oparty na decyzjach podjętych
w trakcie symulacji.

### Animacja ruchu agentów

Wybierz numery pokoleń liczone od zera i ustaw w pliku TOML katalog
`zapis.katalog` bez wcześniejszych wyników lub podaj `--nadpisz`.

```powershell
$env:PYTHONPATH = "src"
python -m moralnosc przebieg konfiguracje/referencyjna_km4.toml --animuj-pokolenia 0 5 20 --fps 20
```

W podkatalogu `animacje/` powstaje osobny GIF dla każdego wybranego
i osiągniętego pokolenia. GIF zawiera klatkę początkową oraz klatkę po
każdym kroku, także po kroku zakończonym wymarciem. Jasność pól oznacza
ilość zasobów, a kolor żywego agenta oznacza akcję wybraną w danym kroku.
Obok liczby żywych widać liczbę udanych darów i kradzieży od początku pokolenia.
Domyślne tempo odtwarzania to 20 klatek na sekundę.

## Uruchamianie serii

Definicja serii łączy konfigurację bazową, wspólne wartości, warianty oraz
ziarna. Każda para wariant–ziarno jest uruchamiana jako osobny przebieg i ma
własny katalog wyników. Przykładem jest `konfiguracje/kalibracja/K1.toml`.

Plik definicji serii składa się z:

- `[seria]` – nazwy serii, ścieżki konfiguracji bazowej, katalogu wyników oraz
  listy ziaren;
- `[stale]` – wartości wspólnych dla wszystkich przebiegów, zapisanych jako
  klucze `"sekcja.pole"`;
- jednej lub wielu tabel `[[warianty]]` – nazwy wariantu i wartości zmienianych
  w tym wariancie, również zapisanych jako `"sekcja.pole"`.

Wartości są nakładane w kolejności: konfiguracja bazowa, wartości stałe,
wartości wariantu, a na końcu automatycznie ustawiane ziarno i katalog danego
przebiegu. Pola `przebieg.ziarno` i `zapis.katalog` nie mogą więc występować
w `[stale]` ani `[[warianty]]`.

Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m moralnosc seria konfiguracje/kalibracja/K1.toml
```

Linux:

```bash
PYTHONPATH=src python -m moralnosc seria konfiguracje/kalibracja/K1.toml
```

Terminal pokazuje numer bieżącego przebiegu, a plik `status.csv` w katalogu
serii przechowuje postęp, czasy i błędy. Aby wznowić serię, wykonaj to samo
polecenie z tą samą konfiguracją. Przebiegi ze statusem `zakonczony`
zachowują wyniki i czas. Przebiegi `przerwany` oraz `w_toku` liczą się od
początku z tym samym ziarnem. Program zgłasza konflikt, jeśli zapisana
konfiguracja się różni albo katalog zawiera wyniki bez wiarygodnego statusu.
Przebieg ze statusem `blad` zostanie uruchomiony ponownie tylko wtedy, gdy
jego katalog wynikowy jest pusty lub jeszcze nie istnieje.

Po przerwaniu serii przez `Ctrl+C` bieżący przebieg otrzymuje status
`przerwany`, a polecenie kończy się krótkim komunikatem i kodem `130`.
Jeżeli przerwano zapis pokolenia, program cofa dopisane w jego trakcie
dane. Wcześniejsze pokolenia pozostają w plikach do ponownego uruchomienia.

Po nagłym zakończeniu procesu status może pozostać `w_toku`. W takiej
sytuacji za zapisane uznaje się pokolenia z pełnym wierszem zakończonym
znakiem nowej linii w `pokolenia.csv`. Program dopisuje te wiersze po
zapisaniu szczegółów. Do analizy kopii wyników należy użyć tylko tych
pokoleń i pominąć urwane wiersze na końcu plików.

### Konfiguracja referencyjna KM4 i serie pilotażowe

`konfiguracje/referencyjna_km4.toml` zawiera ustawienia modelu dla KM4.
Serie `E2`, `E3` i `E4` z katalogu `konfiguracje/km4` odtwarzają warianty
pilotażu z 19 listopada. Każda seria zapisuje wyniki bez `dylematy.csv`.
Konfiguracja `referencyjna.toml` służy do odtwarzania KM3 i serii K5.
Archiwalne pliki `E2.csv`, `E3.csv` i `E4.csv` znajdują się poza
repozytorium.

Z katalogu głównego repozytorium:

```powershell
$env:PYTHONPATH = "src"
python -m moralnosc seria konfiguracje/km4/E2.toml
python -m analiza.zgodnosc_pilotazu wyniki/KM4/E2 "sciezka/do/archiwum/E2.csv"
```

W Bashu:

```bash
PYTHONPATH=src python -m moralnosc seria konfiguracje/km4/E2.toml
PYTHONPATH=src python -m analiza.zgodnosc_pilotazu wyniki/KM4/E2 "sciezka/do/archiwum/E2.csv"
```

W obu poleceniach można podstawić `E3` lub `E4`. Do skróconej próby użyj
kopii definicji TOML z ziarnami `[901, 902, 903]`, wartością
`"przebieg.pokolenia" = 20` i osobnym katalogiem wyników. Skrypt porównuje
pokolenia z archiwum dla wykonanych wariantów i ziaren, w granicach limitu
pokoleń zapisanego w konfiguracji każdego przebiegu. Liczniki porównuje
dokładnie, a różnorodność i dostępne kolumny sondy z tolerancją
bezwzględną `1e-12`.

Warianty, których nie było w archiwum, skrypt oznacza jako pominięte.
Brak ziarna lub pokolenia dla wariantu obecnego w archiwum jest błędem.
Porównanie z ablacją z 25 listopada opisano w [instrukcji analizy KM4](analiza/README.md#eksperymenty-wstępne-km4).

## Analiza wyników

Katalog `analiza` zawiera kontrolę jakości pojedynczego przebiegu,
eksplorację danych pilotażowych, analizę serii kalibracyjnych K1–K4 oraz
analizę opłacalności kradzieży i ciągów dylematów. Instrukcje uruchomienia
i opis tworzonych plików znajdują się w pliku
[`analiza/README.md`](analiza/README.md).

## Uruchamianie testów

Projekt korzysta z układu katalogów `src`, dlatego przed uruchomieniem testów
należy dodać ten katalog do ścieżki importowania.

Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m pytest -q
```

Linux:

```bash
PYTHONPATH=src python -m pytest -q
```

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
├── __main__.py      # interfejs uruchamiania przebiegu z pliku TOML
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
└── zapis.py         # konfiguracja JSON i przyrostowy zapis wyników CSV

konfiguracje/
├── bazowa.toml        # bazowa konfiguracja modelu
├── kalibracja/         # definicje serii kalibracyjnych
├── generuj_pilotaz.py # generowanie konfiguracji P1–P3
└── pilotaz/           # konfiguracje przebiegów pilotażowych

analiza/
├── jakosc.py                 # kontrola jakości i analiza pojedynczego przebiegu
├── eksploracja.py            # eksploracja wyników całego pilotażu
├── kalibracja.py             # analiza serii kalibracyjnych K1–K4
├── oplacalnosc_kradziezy.py  # opłacalność kradzieży i ciągi dylematów w pilotażu
├── weryfikacja.py            # test odbiorczy konfiguracji referencyjnej
├── test_*.py                 # testy skryptów analizy
└── README.md                 # instrukcja uruchamiania analizy

tests/
├── pomocnicze.py    # sprawdzanie niezmienników stanu
└── test_<moduł>.py  # testy jednostkowe i integracyjne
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
