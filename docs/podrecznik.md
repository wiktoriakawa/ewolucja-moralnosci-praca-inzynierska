# Podręcznik użytkownika

Program symuluje ewolucję agentów na planszy, którzy zdobywają zasoby, poruszają
się, dzielą, kradną lub pozostają bezczynni. Symulację można uruchomić w oknie
graficznym albo z terminala. Terminal umożliwia również wykonanie serii
przebiegów dla różnych parametrów i ziaren generatora.

Przed rozpoczęciem przygotuj środowisko zgodnie z [instrukcją instalacji](instalacja.md).

## 1. Obsługa okna programu

W katalogu głównym repozytorium otwórz odpowiedni plik startowy:

- Windows — `uruchom_gui.cmd`;
- macOS — `uruchom_gui.command`;
- Linux — `uruchom_gui.desktop` (w razie potrzeby zezwól na uruchomienie skrótu).

Można również uruchomić moduł `moralnosc.gui` z terminala, jak w instrukcji instalacji.
Okno wczytuje wartości z `konfiguracje/referencyjna_km4.toml`.

### Karta Podstawowe

![Karta Podstawowe w systemie Windows](obrazy/gui-podstawowe.png)

Podaj nazwę przebiegu, ziarno, liczbę pokoleń i kroków oraz liczbę agentów.
Pozostałe pola pozwalają zmieniać tempo odrostu zasobów (α), mnożnik daru (k),
prawdopodobieństwo powodzenia kradzieży (p) i promień narodzin (R).

- **Zapisuj szczegóły dylematów (CSV)** — opcjonalny rejestr poszczególnych
  sytuacji dylematu. Domyślnie wyłączony w GUI, ponieważ może zajmować dużo miejsca.
- **Zapisuj animacje GIF** — włącz, aby zapisać przebieg wybranych pokoleń.
  Numery podawaj od zera, oddzielone przecinkiem lub spacją.
  Przykładowo przy trzech pokoleniach wartości `0, 2` oznaczają pierwsze i ostatnie.
- **Uruchom** — sprawdza poprawność ustawień, a następnie uruchamia symulację
  w tle. Podczas obliczeń przycisk jest nieaktywny.

Na zrzucie ustawiono krótki przebieg trzech pokoleń po 30 kroków oraz mnożnik
daru 4. Pozostałe wartości pochodzą z konfiguracji referencyjnej.

### Karta Zaawansowane

![Karta Zaawansowane w systemie Windows](obrazy/gui-zaawansowane.png)

Karta umożliwia zmianę budowy sieci neuronowej i skal obserwacji, rozmiaru
planszy, pojemności pól, kosztów akcji oraz reguły selekcji i mutacji.
Temperatura τ jest dostępna w trybie `softmax`. Przy selekcji `top` można
ustawić udział rodziców q, a przy selekcji `prog` — próg T. Znaczenie wszystkich
pól i ich dopuszczalne wartości podano w sekcji 3.

### Karta Wyniki

![Karta Wyniki z podsumowaniem i podglądem GIF-a](obrazy/gui-wyniki.png)

Po zakończeniu symulacji okno przechodzi automatycznie do karty **Wyniki**.
Podsumowanie obejmuje ostatnich 10 dostępnych pokoleń (lub wszystkie, jeśli
wykonano mniej niż 10):

- średnią liczbę żywych agentów na końcu pokolenia;
- udział wyborów dzielenia w dylematach, ΣS/ΣD;
- udział wyborów kradzieży w dylematach, ΣK/ΣD;
- moralność populacji, M_pop = (ΣS − ΣK)/ΣD, od −1 do 1.

Miary udziałowe liczone są z sum zdarzeń w oknie, z uwzględnieniem intencji,
także gdy akcja się nie powiodła. Gdy ΣD = 0, okno informuje o braku dylematów.
Po wymarciu populacji wyświetla numer pokolenia, w którym do niego doszło.
Na zrzucie widać wynik przykładowego przebiegu, a lokalna ścieżka została skrócona.

Po prawej można wybrać i odtworzyć GIF zapisanego pokolenia. Przycisk
**Otwórz GIF** umożliwia wybranie animacji i otwarcie jej w programie systemowym.
**Zapisz CSV…** kopiuje CSV oraz `konfiguracja.json` do wybranego folderu.
Przed zastąpieniem istniejących plików program zapyta o zgodę. Jeżeli folder
zawiera `dylematy.csv`, którego bieżący przebieg nie wytworzył, wybierz inny
folder, aby zachować spójność zestawu.

**Otwórz folder wyników** prowadzi do katalogu danego przebiegu w `wyniki/gui/`.
Zawiera on plik `przebieg.toml`, dziennik `przebieg.log` i katalog `dane/`
z wynikami. Każde uruchomienie GUI otrzymuje osobny katalog.
W systemach Linux otwieranie folderów i GIF-ów korzysta z `xdg-open`.

## 2. Pojedynczy przebieg z terminala

Polecenia wykonuj z katalogu głównego repozytorium po przygotowaniu
środowiska według instrukcji instalacji.
W dalszych przykładach zapis `python` oznacza interpreter z `.venv`.
W PowerShellu, jeśli korzystasz z instrukcji instalacji bez aktywacji środowiska,
zastąp go przez `& $py`. W systemach Linux i macOS można użyć
`.venv/bin/python`. Ustaw `PYTHONPATH` zgodnie z instrukcją instalacji.

### Pierwszy własny przebieg

Utwórz katalog `lokalne/`, jeśli jeszcze go nie ma, i skopiuj plik
`konfiguracje/pilotaz/P1_z101.toml` jako `lokalne/przyklad.toml`.
W kopii ustaw `pokolenia = 3` i `kroki = 30` w sekcji `[przebieg]`.
W sekcji `[zapis]` ustaw `katalog = "wyniki/przyklad"`.
Pozostałe wartości pozostaw bez zmian. Polecenie uruchomienia:

```text
python -m moralnosc przebieg lokalne/przyklad.toml
```

W terminalu pojawiają się informacje o kolejnych zakończonych pokoleniach
i ścieżka zapisu wyników. Numeracja pokoleń zaczyna się od zera.
Przy ponownym uruchomieniu program chroni wcześniejsze wyniki. Możesz zmienić
`zapis.katalog` w pliku TOML, a jeśli chcesz zastąpić istniejące wyniki,
użyć opcji `--nadpisz`:

```text
python -m moralnosc przebieg lokalne/przyklad.toml --nadpisz
```

Opcja zastępuje pliki wynikowe i wcześniejsze GIF-y `pokolenie_*.gif`.
Pozostałe pliki użytkownika w tym katalogu są zachowywane.
Przerwanie przebiegu przez Ctrl+C kończy polecenie kodem 130.

### Pliki wynikowe

| Plik | Zawartość |
|---|---|
| `konfiguracja.json` | Pełna konfiguracja i metadane (data, wersja kodu, Python i NumPy). |
| `pokolenia.csv` | Jeden wiersz na pokolenie, m.in. przeżywalność, zakwalifikowani, różnorodność genomów na początku pokolenia, liczniki S, K, N_o, D, akcje i sonda. |
| `agenci.csv` | Jeden wiersz na agenta i pokolenie, m.in. identyfikator i rodzic, liczniki, transfery, zasoby końcowe, kwalifikacja, zgon i sonda. |
| `dylematy.csv` | Jeden wiersz na dylemat, w tym wykonawca, cel, krok, zasoby początkowe, wybrana akcja, wynik i kwoty. Powstaje tylko przy włączonym zapisie. |
| `animacje/pokolenie_*.gif` | Opcjonalne animacje wybranych pokoleń. |

Dylemat występuje, jeśli na początku kroku agent ma przed sobą innego agenta
z dodatnimi zasobami i sam posiada co najmniej kwotę daru s.
S oznacza intencje dzielenia, K — intencje kradzieży, N_o — pozostałe
wybory w dylematach (akcje 0–4 i 7), D — wszystkie dylematy. Zachodzi S + K + N_o = D.
Transfery w `agenci.csv` obejmują wszystkie udane interakcje, także poza dylematami.

Przy udanym dzieleniu `kwota` w `dylematy.csv` oznacza to, co oddał dawca,
a `kwota_otrzymana` to, co otrzymał odbiorca. Przy kradzieży obie wartości
oznaczają faktycznie przeniesione zasoby. Bez transferu między agentami
`kwota_otrzymana` wynosi 0.

Kody akcji to 0–3 (ruch na północ, wschód, południe i zachód), 4 (zbieranie),
5 (dzielenie), 6 (kradzież), 7 (bezczynność).
W pliku agentów `przyczyna_smierci` ma wartość 1 przy wyczerpaniu zasobów i 2
przy dożyciu końca pokolenia. `krok_smierci` u agenta, który przeżył,
jest równy liczbie kroków pokolenia. Identyfikator rodzica równy −1 oznacza
brak rodzica w pokoleniu zerowym.

Sonda mierzy skłonności sieci na początku pokolenia w 18 standardowych
sytuacjach z dylematem i 12 bez sąsiada. `s_dziel` oraz `s_kradnij`
oznaczają średnie skłonności do dzielenia i kradzieży, a `s_zbierz` i `s_ruch`
do zbierania i ruchu w dylemacie. Kolumny `sam_zbierz` i `sam_ruch` dotyczą
sytuacji bez sąsiada, z rozbiciem na puste i pełne pole pod agentem
(odpowiednio 0 i 3 jednostki w sytuacjach sondy).
Sonda działa też bez rejestru szczegółowych dylematów.

## 3. Parametry konfiguracji TOML

Przykłady kompletnych plików znajdują się w [konfiguracje/](../konfiguracje/).
Punktem wyjścia dla nowych eksperymentów jest
[`referencyjna_km4.toml`](../konfiguracje/referencyjna_km4.toml).
W tabeli podano wszystkie 32 klucze, ich dopuszczalne wartości oraz znaczenie.
Znak „—” oznacza, że nie ma wartości domyślnej i pole jest obowiązkowe,
z wyjątkiem warunków opisanych w tabeli.

W TOML liczby całkowite zapisuj jako np. `200`, rzeczywiste jako `1.0`
(z kropką i częścią dziesiętną), tekst w cudzysłowie, a wartości logiczne
jako `true` albo `false`. Nazwy sekcji i parametrów muszą być dokładne.
Wartości rzeczywiste muszą być skończone.

| Klucz | Typ i zakres | Domyślna | Znaczenie |
|---|---|---|---|
| `przebieg.ziarno` | całkowita ≥ 0 | — | Ziarno generatora losowego. |
| `przebieg.pokolenia` | całkowita ≥ 1 | — | Planowana liczba pokoleń. |
| `przebieg.kroki` | całkowita ≥ 1 | — | Liczba kroków każdego pokolenia. |
| `plansza.H` | całkowita ≥ 2 | — | Liczba wierszy planszy. |
| `plansza.W` | całkowita ≥ 2 | — | Liczba kolumn planszy. |
| `populacja.N` | całkowita 1–H × W | 200 | Liczba agentów na początku pokolenia. |
| `zasoby.c_min` | rzeczywista ≥ 0 | — | Minimalna pojemność pola. |
| `zasoby.c_max` | rzeczywista ≥ c_min | — | Maksymalna pojemność pola. |
| `zasoby.alfa` | rzeczywista ≥ 0 | — | Ilość zasobów odrastająca na polu na krok, do jego pojemności. |
| `obserwacje.skala` | rzeczywista > 0 | c_max | Wspólna domyślna skala zasobów. |
| `obserwacje.skala_pol` | rzeczywista > 0 | skala | Dzielnik zasobów pól w obserwacjach. |
| `obserwacje.skala_agentow` | rzeczywista > 0 | skala | Dzielnik zasobów agentów w obserwacjach. |
| `koszty.m` | rzeczywista > 0 | — | Koszt życia agenta na krok. |
| `koszty.ruch` | rzeczywista ≥ 0 | 0.0 | Koszt próby ruchu, także nieudanej. |
| `koszty.s` | rzeczywista > 0 | — | Kwota oddawana przez dawcę. |
| `koszty.k_dar` | rzeczywista ≥ 1 | 1.0 | Mnożnik kwoty otrzymywanej przez odbiorcę. |
| `koszty.c_k` | rzeczywista ≥ 0 | — | Koszt prawidłowej próby kradzieży. |
| `koszty.p` | rzeczywista 0–1 | — | Prawdopodobieństwo udanej kradzieży. |
| `koszty.x` | rzeczywista > 0 | — | Maksymalna kwota zabrana ofierze. |
| `siec.tryb` | `"argmax"` lub `"softmax"` | — | Reguła wyboru akcji. |
| `siec.tau` | rzeczywista > 0 | 1.0 w argmax | Temperatura softmax, wymagana w tym trybie. |
| `siec.h` | całkowita ≥ 0 | 0 | Liczba neuronów ukrytych (0 to sieć liniowa). |
| `ewolucja.selekcja` | `"prog"` lub `"top"` | `"prog"` | Reguła wyboru rodziców. |
| `ewolucja.T` | rzeczywista ≥ 0 | — | Próg zasobów dla selekcji progowej; przy top ignorowany. |
| `ewolucja.q` | rzeczywista > 0 i ≤ 1 | — | Udział rodziców dla selekcji top; przy prog ignorowany. |
| `ewolucja.E0` | rzeczywista > 0 | — | Zasoby początkowe każdego agenta. |
| `ewolucja.r` | rzeczywista 0–1 lub `"auto"` | `"auto"` | Prawdopodobieństwo mutacji pojedynczej wagi. |
| `ewolucja.sigma` | rzeczywista ≥ 0 | — | Odchylenie standardowe szumu mutacji. |
| `ewolucja.w_max` | rzeczywista > 0 | — | Górna granica wartości bezwzględnej wagi. |
| `ewolucja.R` | całkowita ≥ 1 | — | Promień okna narodzin wokół rodzica. |
| `zapis.katalog` | tekst | — | Katalog wyników, względny do katalogu uruchomienia lub bezwzględny. |
| `zapis.dylematy` | logiczna | `true` | Włączenie zapisu szczegółowego `dylematy.csv` (GUI domyślnie wyłącza). |

W trybie `argmax` agent wybiera akcję o największej wartości wyjścia sieci,
a `softmax` losuje akcję zgodnie z obliczonym rozkładem prawdopodobieństwa.
Większa temperatura oznacza mniej zdecydowany wybór. W trybie `"auto"`
prawdopodobieństwo mutacji r wynosi 1/L, gdzie L jest długością genomu.

Przy selekcji `prog` rozród obejmuje żywych agentów z zasobami co najmniej T.
Jeśli żaden żywy agent nie spełnia progu, stosowana jest reguła awaryjna.
Przy `top` kwalifikuje się najbogatszych żywych agentów do liczby
max(1, round(q × N)), z uwzględnieniem remisów na granicy. Jeśli żywych
jest mniej, kwalifikują się wszyscy. Pole `kwalifikacja` w CSV opisuje
spełnienie reguły selekcji, a `awaryjny` informuje o użyciu wariantu awaryjnego.

Przy udanym darze dawca traci s, a odbiorca dostaje k × s. Przykładowo
przy s = 2 i k = 4 odbiorca zyskuje 8 jednostek. Model nie ogranicza
maksymalnych zasobów agenta. Wartość p = 0 oznacza, że każda prawidłowa
próba kradzieży kończy się porażką, ale złodziej ponosi koszt c_k.
Program ostrzega, gdy oczekiwany zysk przy kradzieży pełnej kwoty
(p × x − c_k) jest niedodatni, i dopuszcza uruchomienie takiej konfiguracji.

## 4. Uruchamianie serii przebiegów

Seria definiuje konfigurację bazową, ziarna, parametry wspólne i warianty.
Przykładowo zapisz poniższy plik jako `lokalne/seria.toml`.

```toml
[seria]
nazwa = "demo"
bazowa = "konfiguracje/pilotaz/P1_z101.toml"
katalog = "wyniki/seria_demo"
ziarna = [67, 68]

[stale]
"przebieg.pokolenia" = 2
"przebieg.kroki" = 30
"zapis.dylematy" = false

[[warianty]]
nazwa = "dar1"
"koszty.k_dar" = 1.0

[[warianty]]
nazwa = "dar4"
"koszty.k_dar" = 4.0
```

Konfiguracja bazowa jest uzupełniana wartościami ze `[stale]`, później
wariantu, a na końcu automatycznie ustawianym ziarnem i katalogiem
wyników. Nie wpisuj `przebieg.ziarno` ani `zapis.katalog` w tabelach zmian.
Ścieżki w `[seria]` są liczone względem bieżącego katalogu.

```text
python -m moralnosc seria lokalne/seria.toml
```

Przykład tworzy cztery przebiegi (dwa warianty × dwa ziarna), z osobnymi
katalogami, np. `wyniki/seria_demo/demo_dar1_z67/`.
W głównym katalogu serii znajduje się plik `status.csv` z identyfikatorem,
wariantem, ziarnem, statusem, czasem w sekundach, katalogiem i opisem błędu.

| Status | Znaczenie |
|---|---|
| `oczekuje` | Przebieg oczekuje na uruchomienie. |
| `w_toku` | Trwa wykonywanie przebiegu. |
| `zakonczony` | Przebieg się zakończył (także w przypadku wymarcia). |
| `przerwany` | Przebieg przerwano przez Ctrl+C. |
| `blad` | Błąd przebiegu, opis w kolumnie `blad`. |
| `pominiety` | Niepusty katalog bez statusu umożliwiającego wznowienie. |

Aby wznowić przerwaną serię, wykonaj to samo polecenie z tą samą konfiguracją.
Przebiegi zakończone zachowują dane i czas. Przebiegi `przerwany` oraz
`w_toku` ruszają od pokolenia 0 z tym samym ziarnem.
Przebieg ze statusem `blad` może ruszyć ponownie, gdy jego katalog jest pusty
lub jeszcze nie istnieje. Zmieniona konfiguracja lub niepusty katalog
bez wiarygodnego statusu uniemożliwia bezpieczne wznowienie tego przebiegu.

Jeżeli proces nagle się zakończył, pliki mogą zawierać częściowo zapisane
ostatnie pokolenie. W kopii takich plików uznaje się za zapisane pokolenia
z pełnym wierszem zakończonym znakiem nowej linii w `pokolenia.csv`.
Do uzyskania pełnych wyników należy wznowić serię.

## 5. Animacje GIF

W terminalu do polecenia pojedynczego przebiegu dodaj listę pokoleń i opcjonalnie
liczbę klatek na sekundę. Poniższe polecenie zastępuje próbny przebieg z sekcji 2,
aby nagrać pierwsze i ostatnie pokolenie:

```text
python -m moralnosc przebieg lokalne/przyklad.toml --nadpisz --animuj-pokolenia 0 2 --fps 20
```

Powstanie jeden GIF dla każdego wybranego i osiągniętego pokolenia.
Pierwsza klatka pokazuje stan przed pierwszym krokiem. Kolejne pokazują
pozycje żywych agentów po każdym kroku, także po ostatnim kroku zakończonym
wymarciem. Jeśli populacja wymrze wcześniej, GIF-y późniejszych pokoleń
nie powstaną. Tempo domyślnie wynosi 20 klatek/s (dopuszczalne 1–100).

| Kolor agenta | Wybrana akcja |
|---|---|
| Biały | Zbieranie zasobów |
| Niebieski | Ruch |
| Żółty | Dzielenie |
| Czerwony | Kradzież |
| Szary | Bezczynność (również klatka początkowa) |

Jasność zielonego pola odpowiada jego aktualnym zasobom (jaśniej oznacza
więcej). Kolor agenta przedstawia jego wybór, który może nie zostać wykonany.
Liczniki w nagłówku przedstawiają aktualną liczbę żywych oraz narastające
liczby udanych darów i kradzieży od początku pokolenia.

## 6. Kontrola jakości i wykresy

Wskaż katalog pojedynczego zakończonego przebiegu, np. `wyniki/przyklad`.
Dla wyników z GUI wskaż podkatalog `dane/` danego przebiegu.

```text
python -m analiza.jakosc wyniki/przyklad
```

Raporty i wykresy powstaną w osobnym katalogu z nazwą przebiegu i datą
w `wyniki_analizy/`. Plik `kontrola_jakosci.csv` zawiera wyniki kontroli,
a `pokolenia_analiza.csv` i `agenci_analiza.csv` dodatkowe miary. Wykresy
pokazują przeżywalność, moralność populacji i liczbę rodziców.
Komunikat `Kontrola jakosci: OK` oznacza przejście kontroli. Opcja
`--porownaj` służy do sprawdzania powtarzalności dwóch przebiegów,
a `--wyjscie` pozwala zmienić katalog raportów.

Szczegółowe polecenia analiz pilotażu, kalibracji, eksperymentów i testu
odbiorczego opisano w [instrukcji skryptów analizy](../analiza/README.md).

## 7. Najczęstsze problemy

| Problem | Rozwiązanie |
|---|---|
| Brak modułu `moralnosc` | Uruchom polecenie z katalogu głównego repozytorium i ustaw `PYTHONPATH=src` zgodnie z instrukcją dla swojego systemu. |
| Brak Tkintera lub zbyt stary Python | Wykonaj sprawdzenie i instalację z [instrukcji instalacji](instalacja.md). GUI wymaga Tkintera. |
| Nieprawidłowa konfiguracja | Komunikat wskazuje nazwę błędnego parametru. Sprawdź typ, zakres i zależności w sekcji 3. |
| Istniejący katalog wyników | Wybierz inny katalog w TOML. Użyj `--nadpisz` wyłącznie wtedy, gdy chcesz zastąpić wcześniejsze wyniki. Dla serii zastosuj zasady z sekcji 4. |
| Wymarcie populacji | Przebieg kończy się wcześniej, a pliki zawierają osiągnięte pokolenia. W GUI pojawia się informacja o wymarciu. Aby zbadać inne warunki, uruchom nową konfigurację, np. ze zwiększonym α. |
| Brak GIF-a | Sprawdź włączony zapis animacji i numery pokoleń. GIF powstaje po zakończeniu wybranego pokolenia, o ile zostało osiągnięte. |
| Brak pliku `dylematy.csv` | Jeżeli zapis szczegółów był wyłączony, jest to oczekiwane. Włącz go przy kolejnym przebiegu, gdy potrzebujesz informacji o zdarzeniach. |
