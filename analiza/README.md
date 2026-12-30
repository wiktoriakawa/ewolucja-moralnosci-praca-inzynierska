# Podstawowa analiza wyników

Moduł `jakosc.py` sprawdza jakość danych jednego przebiegu symulacji,
oblicza podstawowe miary pokoleń i tworzy wykresy. Nie sprawdza założeń
konkretnych przebiegów pilotażowych P1–P3.

Skrypty w katalogu:

- `jakosc.py` – kontrola jakości jednego przebiegu (sekcje poniżej);
- `eksploracja.py` – eksploracja danych pilotażu (sekcja „Eksploracja danych
  pilotażu”);
- `kalibracja.py` – analiza serii kalibracyjnych (sekcja „Analiza serii
  kalibracyjnych”);
- `oplacalnosc_kradziezy.py` – opłacalność kradzieży i ciągi dylematów
  (sekcja o tej samej nazwie).

## Dane wejściowe

Należy wskazać katalog jednego przebiegu zawierający pliki:

```text
konfiguracja.json
pokolenia.csv
agenci.csv
```

`dylematy.csv` jest wymagany, jeżeli zapis dylematów był włączony. Dla
`zapis.dylematy = false` raport odnotowuje pominięcie kontroli szczegółowych
zdarzeń. Eksploracja pilotażu, analiza opłacalności kradzieży oraz analizy
K1 i K4 wymagają tego pliku w przebiegach, z których odczytują dylematy.

Przed uruchomieniem trzeba zainstalować zależności projektu i aktywować
środowisko wirtualne. Polecenia należy wykonywać z katalogu głównego
repozytorium.

## Uruchomienie

Przykład analizy jednego przebiegu w PowerShellu:

```powershell
$env:PYTHONPATH = "src"
python -m analiza.jakosc wyniki/P2_niedobor_z201 `
    --wyjscie wyniki_analizy
```

Argument `--wyjscie` wskazuje katalog bazowy i jest opcjonalny. Bez niego
zostanie użyty katalog `wyniki_analizy`. Wewnątrz skrypt automatycznie tworzy
osobny katalog zawierający nazwę przebiegu oraz datę i czas analizy, np.:

```text
wyniki_analizy/P2_niedobor_z201_2026-11-02_15-30-12/
```

Dzięki temu kolejne uruchomienia nie nadpisują wcześniejszych wyników.

Kontrola obejmuje m.in. ciągłość numerów pokoleń, zgodność agregatów
pokoleń z danymi agentów, przypisanie dylematów do agentów, reguły śmierci
i kwalifikacji oraz zgodność klas, wyników i kwot akcji.

## Kontrola powtarzalności

Opcja `--porownaj` sprawdza wymaganie NF-03 przez porównanie plików CSV
dwóch przebiegów wykonanych z tą samą konfiguracją i ziarnem. Gdy w co
najmniej jednym przebiegu zapis dylematów jest wyłączony, raport odnotowuje
pominięcie porównania `dylematy.csv`.

```powershell
$env:PYTHONPATH = "src"
python -m analiza.jakosc wyniki/P3_a `
    --porownaj wyniki/P3_b `
    --wyjscie wyniki_analizy
```

Plik `konfiguracja.json` nie jest porównywany, ponieważ zawiera czas
uruchomienia przebiegu.

## Wyniki

Skrypt tworzy:

- `kontrola_jakosci.csv` – wynik każdej kontroli wraz ze szczegółami;
- `pokolenia_analiza.csv` – dane pokoleń rozszerzone o `M_pop` i liczbę
  rodziców;
- `agenci_analiza.csv` – jeden wiersz na agenta i pokolenie, z kolumnami
  `pokolenie`, `id`, `S`, `K`, `D`, `M` i `M_wyg`. Skrypt liczy `M = (S - K) / D`
  i `M_wyg = (S - K) / (D + 2)` z `agenci.csv`. Przy `D = 0` pole `M` jest
  puste, a `M_wyg` wynosi `0`;
- `przezywalnosc.png` – przeżywalność w kolejnych pokoleniach;
- `moralnosc_populacji.png` – wartość `M_pop` w kolejnych pokoleniach;
- `liczba_rodzicow.png` – liczbę rodziców w kolejnych pokoleniach.

Moralność populacji jest liczona według wzoru:

```text
M_pop = (S - K) / D
```

Gdy w pokoleniu nie wystąpił żaden dylemat (`D = 0`), `M_pop` otrzymuje
wartość `NaN`.

## Kod zakończenia

Program zwraca kod `0`, jeżeli wszystkie kontrole jakości przeszły, oraz
kod `1`, jeżeli wykryto niezgodność. Szczegóły znajdują się wtedy w pliku
`kontrola_jakosci.csv`.

## Opłacalność kradzieży i ciągi dylematów

Skrypt `oplacalnosc_kradziezy.py` liczy z plików `dylematy.csv` pilotażu, bez nowej
symulacji, dwie tabele do decyzji o biernych dylematach (#21):

- odsetek dylematów, w których hipotetyczny oczekiwany zysk z kradzieży
  `p · min(x, zasoby_celu) − c_k` był ujemny – przy zasobach celu z początku kroku,
  a nie w chwili wykonania kradzieży;
- ciągi dylematów (kolejne kroki z zapisanym dylematem wobec tego samego celu)
  oraz udział akcji obojętnych u agentów z `D ≥ 200`.

Dane wejściowe: lokalny katalog z podkatalogami przebiegów P1–P2 (np. `P1_z101`,
`P2_niedobor_z201`), w każdym `konfiguracja.json` i `dylematy.csv`. Opcja `--serie`
wybiera przebiegi po początku nazwy (domyślnie `P1 P2`); `p`, `x` i `c_k` muszą być
takie same we wszystkich przebiegach.

```powershell
$env:PYTHONPATH = "src"
python -m analiza.oplacalnosc_kradziezy lokalne/wyniki_pilotazu `
    --serie P1 P2 --wyjscie wyniki/analiza/oplacalnosc
```

Skrypt tworzy (wiersz = seria i `alfa`):

- `oplacalnosc.csv` – liczbę przebiegów i dylematów, `ujemny_zysk` (odsetek łącznie
  dla ziaren, więc ważony liczbą dylematów), `ujemny_zysk_min` i `ujemny_zysk_max`
  (zakres odsetka w przebiegach) oraz te same odsetki wśród kradzieży i dzieleń;
- `ciagi_dylematow.csv` – liczbę agentów z `D ≥ 1`, mediany `D` i liczby ciągów,
  `udzial_D200`, `dlugie_ciagi_wsrod_D200` (udział agentów z najwyżej 2 ciągami –
  długie powtarzanie dylematu, niekoniecznie bierność), `obojetne_wsrod_D200`
  (średni udział akcji obojętnych w dylematach agenta) i `ciagi_na_D`. Gdy żaden
  agent nie ma `D ≥ 200`, obie miary „wśród D200” mają wartość `NaN`.

Ciąg nie jest pełnym fizycznym spotkaniem: krok, w którym cel stoi dalej przed
agentem, ale warunki dylematu nie są spełnione, nie ma wiersza w `dylematy.csv`
i przerywa ciąg.

## Eksploracja danych pilotażu

Skrypt `eksploracja.py` liczy z zapisanych plików CSV pilotażu (serie P1
i P2; P3 pomija, bo służy tylko powtarzalności) profil zachowań oraz
współczynniki `M`, `M_wyg` i `M_pop`, wypisuje liczby i zapisuje wykresy
i tabele LaTeX-a do punktów 4.3.1 i 4.4 dokumentu etapu 2. Symulacji nie
uruchamia – poza odtworzeniem pokolenia zerowego na potrzeby punktu 4.4.3.

Dane wejściowe: lokalny katalog z podkatalogami przebiegów pilotażu (np.
`P1_z101`, `P2_niedobor_z201`), w każdym `konfiguracja.json`, `pokolenia.csv`,
`agenci.csv` i `dylematy.csv`; potrzebne są obie serie, P1 i P2.

```powershell
$env:PYTHONPATH = "src"
python -m analiza.eksploracja lokalne/wyniki_pilotazu --wyjscie wyniki/analiza
```

Opcje: `--wyjscie` (domyślnie `wyniki/analiza`), `--a` (wygładzanie `M_wyg`,
domyślnie 2) i `--D-min` (próg liczby dylematów, domyślnie 5). Skrypt tworzy
w katalogu wyjściowym (tabele LaTeX-a w podkatalogu `tabele/`):

- punkt 4.3.1 – `D_podsumowanie.csv`, `M_rozrzut_wg_D.csv`, `histogram_D.pdf`,
  `M_od_D.pdf`, `tabele/tab_dylematy.tex`, `tabele/tab_rozrzut.tex`;
- punkt 4.4.2 – `statystyki_P1.csv`, `statystyki_P2_*.csv`,
  `tabele/tab_statystyki_P1.tex`, `tabele/tab_statystyki_P2.tex`;
- punkt 4.4.3 – `udzialy_akcji_P1.csv`, `pokolenie_zerowe.pdf`;
- punkt 4.4.4 – `przebieg_w_pokoleniach.csv`, `przebieg_wybrane_pokolenia.csv`,
  `akcje_w_pokoleniach.csv`, `przezywalnosc.pdf`, `M_pop.pdf`,
  `akcje_w_pokoleniach.pdf`.

Funkcje wczytujące dane z `eksploracja.py` wykorzystują też `kalibracja.py`
i `oplacalnosc_kradziezy.py`, więc ich zmiana wymaga uruchomienia testów
wszystkich trzech skryptów.

## Analiza serii kalibracyjnych

Skrypt `kalibracja.py` podsumowuje serię kalibracyjną uruchomioną trybem
serii: K1, K2, K2b, K3 albo K4 (pytania, warianty i kryteria wyboru opisuje
`konfiguracje/kalibracja/plan_kalibracji.md`). Dla każdego wariantu liczy
średnią i odchylenie między ziarnami, sprawdza warunki dopuszczalności
z planu, a w K2, K2b, K3 i K4 wskazuje też wariant wybrany według reguły
z planu.

Dane wejściowe: katalog serii, czyli `katalog` z sekcji `[seria]` pliku serii
(np. `wyniki/K3`). Analiza bierze tylko przebiegi ze statusem `zakonczony`
w `status.csv`, a gdy tego pliku nie ma – wszystkie podkatalogi
z `konfiguracja.json`. Z każdego przebiegu czyta `pokolenia.csv`
i `agenci.csv`, a w K1 i K4 także `dylematy.csv`. K3 i K4 wymagają kolumny
`roznorodnosc` w `pokolenia.csv`, czyli danych z wersji kodu z pomiarem
różnorodności genetycznej.

```powershell
$env:PYTHONPATH = "src"
python -m moralnosc seria konfiguracje/kalibracja/K3.toml
python -m analiza.kalibracja K3 wyniki/K3 --wyjscie wyniki/analiza/K3
```

Opcje: `--wyjscie` (domyślnie `wyniki/analiza/<seria>`), `--a` (wygładzanie
`M_wyg`, domyślnie 2), `--D-min` (próg liczby dylematów, domyślnie 5)
i `--ostatnie` (z ilu ostatnich pokoleń uśredniać miary końcowe, domyślnie
5). Seria K1b jest w planie, ale jej analizy jeszcze nie ma – skrypt kończy
się wtedy kodem 2.

Skrypt wypisuje tabelę wariantów i listę wariantów dopuszczalnych, a do
katalogu wyjściowego zapisuje `<seria>_podsumowanie.csv`,
`<seria>_podsumowanie.tex` (tabela do dokumentu z etykietą `tab:<seria>`;
liczb w niej nie poprawia się ręcznie, tylko uruchamia skrypt ponownie)
oraz wykresy:

| Seria | Wykresy |
|---|---|
| K1 | `K1_koncentracja.pdf`, `K1_entropia.pdf` |
| K2, K2b | `<seria>_zakwalifikowani.pdf`, `<seria>_awaryjny.pdf` |
| K3 | `K3_roznorodnosc.pdf`, `K3_odziedziczalnosc.pdf` |
| K4 | `K4_kontakty.pdf` |

## Test odbiorczy konfiguracji KM4

Domyślna seria `konfiguracje/km5/odbior.toml` wykonuje dwa przebiegi
konfiguracji referencyjnej KM4 po 500 pokoleń, z ziarnem 801 i włączonym
zapisem dylematów. Uruchom test w katalogu głównym repozytorium po
zainstalowaniu zależności. Przy ponownym pomiarze wybierz świeży katalog
wyników w definicji serii albo przenieś poprzedni katalog `wyniki/KM5/odbior`.

```bash
PYTHONPATH=src python -m analiza.weryfikacja
```

```powershell
$env:PYTHONPATH = "src"
python -m analiza.weryfikacja
```

Skrypt porównuje pliki CSV bajt w bajt (NF-03), wykonuje kontrolę jakości
i sprawdza limity na przebieg: 30 minut (NF-06) i 1 GiB danych (NF-07).
Szczyt pamięci całego procesu weryfikacji, razem z analizą CSV, porównuje
z limitem 8 GiB. Surowe wyniki trafiają do `wyniki/KM5/odbior`.

Z katalogu `wyniki/analiza/odbior` zachowaj `odbior_weryfikacja.json`
(szczyt pamięci, parametry komputera, łączny czas i wyniki kontroli)
oraz `odbior_podsumowanie.csv` (czas i rozmiar danych każdego przebiegu).
Powstają też tabela LaTeX i wykres PDF. Kod wyjścia `0` oznacza zaliczenie,
`1` oznacza niespełniony warunek, a `2` błąd wykonania weryfikacji.

Starszą serię KM3 uruchomisz przez `python -m analiza.weryfikacja konfiguracje/kalibracja/K5.toml`.
Jej raporty trafiają domyślnie do `wyniki/analiza/K5`. Opcja `--wyjscie`
zmienia katalog raportu.

### Krótkie scenariusze NF-01

Przy ustawionym `PYTHONPATH=src` można uruchomić każdy wariant osobno.
Każda definicja używa ziarna 902 i planuje 30 pokoleń.

```bash
python -m moralnosc seria konfiguracje/km5/nf01_niedobor.toml
python -m moralnosc seria konfiguracje/km5/nf01_kradziez.toml
python -m moralnosc seria konfiguracje/km5/nf01_dar.toml
```

## Eksperymenty wstępne KM4

Z katalogu głównego repozytorium uruchom cztery serie na ziarnach 901–916.
Każda zapisuje do osobnego katalogu, więc polecenia można uruchomić
w osobnych terminalach.

```powershell
$env:PYTHONPATH = "src"
python -m moralnosc seria konfiguracje/km4/E2.toml
python -m moralnosc seria konfiguracje/km4/E3.toml
python -m moralnosc seria konfiguracje/km4/E4.toml
python -m moralnosc seria konfiguracje/km4/wrazliwosc.toml
python -m analiza.eksperymenty_wstepne
```

Wyniki przebiegów trafiają do `wyniki/KM4`. Analiza wymaga zakończenia
wszystkich zaplanowanych przebiegów i zapisuje raport w
`wyniki/analiza/KM4-wstepne`. Przy błędach kończy się ze statusem 1
i zapisuje szczegóły w `kontrola_jakosci.csv`. Tabele LaTeX wymagają
pakietu `booktabs`.

| Plik | Zawartość |
|---|---|
| `miary_ziaren.csv` | Wynik każdego ziarna w każdym wariancie. |
| `srednie_wariantow.csv` | Średnie po ziarnach oraz liczba ziaren z utrwalonym dzieleniem lub kradzieżą. |
| `roznice_par.csv` | Różnica wariant minus odniesienie, 95% przedział, liczba par i liczba różnic o każdym znaku. |
| `metadane.json` | Okna, konfiguracje wariantów i identyfikatory commitów z wyników każdego ziarna. |
| `*_srednie.tex`, `*_roznice.tex`, `*_efekty.pdf` | Tabele i wykresy do dokumentu KM4. |

E2 używa pokoleń 30–39, a E3, E4 i wrażliwość pokoleń 70–79. Pary
dobieramy po ziarnie i losujemy 10 000 prób bootstrap ze zwracaniem
z różnic w parach. Każde porównanie i każda miara mają stałe ziarno
bootstrapu wyznaczane z nazw obu wariantów i miary. Średnie różnice i przedziały są
w jednostkach miary, więc różnica udziału 0,10 oznacza 10 p.p. Zgodność
kierunku to liczba par o znaku zgodnym ze średnią różnicą.

Udziały intencji S/D, K/D i współczynnik M liczymy z sum w oknie każdego ziarna.
Utrwalenie to odpowiedni udział równy co najmniej 0,2. Średnie zasoby
liczymy wśród agentów żywych na końcu pokolenia. W miarach przeżycia
zostają wszystkie ziarna, z zerem żywych w pokoleniach po wymarciu.
Miary zachowania korzystają z ziaren, które dożyły końca. Przy braku
dylematów S/D, K/D i M pozostają nieokreślone.

Różnice `zywi_p0` są zerowe, gdy warianty różnią się wyłącznie selekcją,
promieniem narodzin lub siłą mutacji. Te parametry zaczynają działać
przy tworzeniu następnego pokolenia. W porównaniach `bez_top`,
`bez_skal` i `tau2` odejmujemy wynik uproszczonego wariantu od
pełnej konfiguracji KM4, czyli `E3/p0.5`.

### Porównanie z archiwum pilotażu KM4

Serie E2, E3 i E4 z katalogu `konfiguracje/km4/` odtwarzają warianty
pilotażu z 19 listopada. Każda zapisuje wyniki bez `dylematy.csv`.
Archiwalne pliki `E2.csv`, `E3.csv` i `E4.csv` znajdują się poza repozytorium.
Po uruchomieniu odpowiedniej serii wykonaj, np. dla E2, polecenie:

```text
python -m analiza.zgodnosc_pilotazu wyniki/KM4/E2 "sciezka/do/archiwum/E2.csv"
```

W poleceniu można podstawić E3 lub E4. Do skróconej próby użyj kopii
definicji TOML z ziarnami `[901, 902, 903]`, ustawieniem
`"przebieg.pokolenia" = 20` i osobnym katalogiem wyników.
Porównanie obejmuje wykonane warianty i ziarna w granicach limitu pokoleń
z konfiguracji przebiegu. Liczniki są porównywane dokładnie, a różnorodność
i dostępne kolumny sondy z tolerancją bezwzględną `1e-12`.
Warianty nieobecne w archiwum są pomijane, brak ziarna lub pokolenia
dla wariantu obecnego w archiwum jest błędem.

Do sprawdzenia zgodności z ablacją z 25 listopada użyj pliku CSV
z danymi poszczególnych pokoleń z archiwum
`asystent/Lab04/ablacja_2026-11-25/`. Skrypt rozpoznaje archiwalne
nazwy `pelny-tau1` i `pelny-sigma0.2` jako `tau1` i `sigma02`.

```powershell
$env:PYTHONPATH = "src"
python -m analiza.zgodnosc_pilotazu wyniki/KM4/wrazliwosc "sciezka/do/archiwum/plik_z_pokoleniami.csv"
```

```bash
PYTHONPATH=src python -m analiza.zgodnosc_pilotazu wyniki/KM4/wrazliwosc "sciezka/do/archiwum/plik_z_pokoleniami.csv"
```

## Serie docelowe

Analiza serii A, B, C, C_ruch i D według `konfiguracje/eksperymenty/plan_eksperymentow.md`
(okno 180–199, ziarna 1001–1020). Wszystkie tabele i wykresy tworzy jedno polecenie:

```powershell
$env:PYTHONPATH = "src"
python -m analiza.eksperymenty_docelowe wyniki/KM4
```

Raport trafia do `wyniki/analiza/KM4-docelowe`. Potrzebne są zakończone przebiegi
wszystkich pięciu serii. Przebiegi niezaliczone w kontroli jakości są wyłączane i wypisane na końcu.

| Plik | Zawartość |
|---|---|
| `przewidywania.csv`, `przewidywania_liczbowe.csv` | Ocena każdego przewidywania z planu (sekcje 6 i 7). |
| `roznice_par.csv`, `<seria>_*.tex`, `<seria>_efekty.pdf` | Porównania wariantów w parach ziaren. |
| `CA1_*`, `CA2_*`, `CA3_*` | Moralność w czasie, moralność a przeżycie i kwalifikacja, klasy strategii. |
| `D_sieci.*`, `D_sonda.tex`, `D_w_czasie.pdf` | Sieci o różnym h: okno, pokolenia 30–39, czas, pokolenie 0. |
| `D_sieci_roznice.csv` | Zasoby w pokoleniach 30–39 i czas na pokolenie w parach ziaren. |
| `stabilnosc_CA2*`, `stabilnosc_CA3*` | Te same wnioski dla a ∈ {1, 2, 5} i D_min ∈ {3, 5, 10}. |

W serii D pary ziaren mają wspólną tylko planszę, a większa sieć od pokolenia 0 decyduje
mniej losowo (`pewnosc_p0` w `D_sieci.csv`). Różnice między h nie wynikają więc tylko
z wielkości sieci (plan, sekcja 12).

Pliki CSV nie zapisują, czy ruch się udał. Udział ruchów w ścianę liczy osobne polecenie,
które powtarza po 5 przebiegów z kosztem ruchu 0; 0,25 i 0,5 (ok. 10 minut)
i sprawdza ich zgodność z zapisanymi wynikami:

```powershell
python -m analiza.pchanie_sciany wyniki/KM4
```
