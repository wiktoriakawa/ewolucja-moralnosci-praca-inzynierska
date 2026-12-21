# Plan eksperymentów docelowych KM4 (issue #75)

**Wersja 1.2 (19.12.2026).** Plan, miary, przewidywania i kryteria spisane **przed** uruchomieniem pierwszej serii docelowej (kryterium akceptacji #75). Decyzje metodyczne: Wiktoria (A/R metodyki eksperymentów); akceptacja planu – zatwierdzenie PR przez oboje. Definicje serii leżą obok: `A.toml`, `B.toml`, `C.toml`, `C_ruch.toml` (opcjonalnie), `C0_alfa.toml` (przegląd α), `D.toml` (liczba neuronów, #77).

## 1. Cel

Odpowiedzieć na cele analityczne z Lab01:
- **CA-1** – jak zmienia się średni współczynnik moralności populacji w kolejnych pokoleniach, zależnie od zasobów;
- **CA-2** – moralność agenta a jego przeżywalność i kwalifikacja do rozrodu;
- **CA-3** – jakie strategie występują (klasyfikacja na podstawie historii decyzji);
- **CA-4** – jak parametry wpływają na występowanie strategii.

Czynnikami są **bodźce i środowisko** – mnożnik daru k, szansa udanej kradzieży p, lokalność narodzin R, odrost zasobów α – a nie dalsze strojenie parametrów modelu (decyzja 11 z #64). Model jest już ustalony w konfiguracji referencyjnej KM4.

## 2. Konfiguracja bazowa

`konfiguracje/referencyjna_km4.toml` (#70) = `referencyjna.toml` z KM3 i cztery zmiany reguł z #64:
- selekcja „top”, q = 0,3;
- osobne skale wejść: pola / 5, agenci / 50;
- τ = 0,5;
- k = 1.

Pozostałe wartości z KM3:
- plansza 64 × 64, N = 200, 300 kroków;
- α = 0,95, pojemność pól z [1, 5];
- m = 1, ruch 0, s = 2, c_k = 1, p = 0,5, x = 5;
- h = 8, E0 = 50, σ = 0,4, r = 3/L = 0,025, w_max = 4, R = 2.

W każdej serii dodatkowo (`[stale]`): **200 pokoleń** i **zapis bez `dylematy.csv`** Wszystkie miary liczymy z `pokolenia.csv` i `agenci.csv`.

## 3. Miary

**Okno:** pokolenia 180–199 (ostatnie 20 z 200). Miara przebiegu = wartość z całego okna (sumy liczników albo średnia po pokoleniach).

| Symbol | Miara | Skąd | Cel |
|---|---|---|---|
| S/D | udział dzieleń w dylematach: ΣS / ΣD w oknie | `pokolenia.csv` | CA-1, CA-4 |
| K/D | udział kradzieży w dylematach: ΣK / ΣD | `pokolenia.csv` | CA-1, CA-4 |
| M_pop | współczynnik moralności populacji (ΣS − ΣK) / ΣD (D7); w CA-1 także przebieg w czasie (wszystkie pokolenia) | `pokolenia.csv` | CA-1 |
| żywi | średnia liczba żywych na końcu pokolenia (po wymarciu = 0, sekcja 8); liczba ziaren z wymarciem | `pokolenia.csv` | wszystkie |
| zasoby | średnie zasoby żywych na końcu pokolenia | `agenci.csv` | wszystkie |
| ρ | różnorodność genetyczna | `pokolenia.csv` | opis |
| akcje | udział zbierania i ruchu wśród wszystkich akcji (`akcja_*`) | `pokolenia.csv` | C, C_ruch |
| sonda | skłonność do dzielenia i kradzieży w dylemacie; zbieranie na pustym i pełnym polu (#69) | `pokolenia.csv`, `agenci.csv` | CA-3, uzupełniająco |
| Δ_kw | CA-2: średnie M_wyg = (S − K)/(D + 2) zakwalifikowanych − niezakwalifikowanych żywych, tylko agenci z D ≥ 5 (D8); średnia po pokoleniach okna | `agenci.csv` | CA-2 |
| Δ_przez | CA-2: średnie M_wyg dożywających − zmarłych (D ≥ 5) | `agenci.csv` | CA-2 |
| klasy | CA-3: udział agentów (D ≥ 5) w klasach: **dzielący** – S/D ≥ 0,2 i S > K; **kradnący** – K/D ≥ 0,2 i K > S; **obojętni** – pozostali; agenci z D < 5 – osobno („mało dylematów”) | `agenci.csv` | CA-3, CA-4 |

CA-3 bez osobnego modułu (decyzja 15 z #64): klasy z profilu decyzji jak wyżej oraz strategie warunkowe z sondy (np. „zbiera tylko na pełnym polu”, „dzieli się w dylemacie”). **Próg 0,2 i D_min = 5 ustalamy teraz, przed seriami.** Stabilność a i D_min sprawdza #77.

## 4. Eksperymenty

| Seria | Pytanie (cel) | Warianty | Przebiegów | Wariant odniesienia |
|---|---|---|---|---|
| **A** (`A.toml`) | Czy dar, który tworzy zasoby, ewoluuje i czy potrzebuje pokrewieństwa sąsiadów? (CA-4, CA-1) | k ∈ {1, 2, 3, 4, 6, 8} × R ∈ {2, 63} | 12 × 20 = 240 | k = 1 przy tym samym R; R = 2 przy tym samym k |
| **B** (`B.toml`) | Jak opłacalność kradzieży wpływa na kradzież i przeżycie? (CA-4) | p ∈ {0; 0,25; 0,5; 0,75; 1} × R ∈ {2, 63} | 10 × 20 = 200 | p = 0 przy tym samym R; R = 2 przy tym samym p |
| **C** (`C.toml`) | Jak dostępność zasobów zmienia moralność populacji? (CA-1, CA-4) | α ∈ {0,85; 0,95; 2} × k ∈ {1, 4} | 6 × 20 = 120 | α = 0,95 przy tym samym k |
| C_ruch (opcjonalnie, `C_ruch.toml`) | Czy koszt ruchu zmienia zachowanie (np. pchanie ściany)? (decyzja 12) | ruch ∈ {0,25; 0,5} | 2 × 20 = 40 | A/k1_R2 (ruch 0) |
| C0_alfa (`C0_alfa.toml`) | Od jakiego α populacja nie wymiera? (uzasadnienie α w C) | α ∈ {0,5; 0,7; 0,75; 0,8; 0,85}, 25 pokoleń, ziarna 1101–1108 | 5 × 8 = 40 | – |
| D (`D.toml`, #77) | Ile neuronów ukrytych? Czy mała sieć potrafi wykształcić dzielenie? (karta tematu, CA-4) | h ∈ {0, 4, 8, 16} × k ∈ {1, 8}, r = 3/L dla każdego h | 8 × 20 = 160 | h = 8 przy tym samym k; k = 1 przy tym samym h |

Wartości k = 3 i p ∈ {0,25; 0,75} są nowe względem pilotażu – zagęszczają miejsca, gdzie pilotaż sugerował próg. Przy p = 0 walidacja wypisuje ostrzeżenie o nieopłacalnej kradzieży (#67). To zamierzone – wariant sprawdza właśnie brak opłacalności.

**Dlaczego α = 0,85, a nie 0,5?** Próba 05.12 (ziarna 1101–1108, 25 pokoleń; do odtworzenia serią `C0_alfa`):
- α = 0,5 – wymarcie w 2 z 3 ziaren;
- α = 0,7 – w 3 z 8;
- α = 0,75 – w 1 z 8;
- α = 0,8 i 0,85 – w 0 z 8; po pokoleniu 0 zostaje 2–14 żywych przy α = 0,8 i 11–25 przy α = 0,85.

Próg przeżycia strategii „stój i zbieraj” to α > 0,83 (Lab02). α = 0,85 to zarazem „niedobór” z pilotażu P2 w Lab02. **Decyzja (05.12.2026, Wiktoria): w serii C α = 0,85 zamiast 0,5 z opisu #75.**

## 5. Ziarna i powtórzenia

- **20 ziaren, 1001–1020, te same we wszystkich wariantach A, B, C i C_ruch** (decyzja 11). Porównania robimy w parach ziaren – ten sam start, inna wartość czynnika.
- Ziarna są rozłączne z KM3 (4xx–8xx), z pilotażem (9xx) i z przeglądem α (1101–1108).
- Wariant × ziarno = jeden przebieg w `wyniki/KM4/<seria>/<seria>_<wariant>_z<ziarno>/`. Wersja kodu jest w `konfiguracja.json`.

## 6. Analiza i kryteria

Dla każdego porównania (wariant − odniesienie) liczymy różnicę miary w każdej parze ziaren i podajemy:
1. średnią różnicę;
2. 95 % przedział bootstrap: percentylowy, 10 000 losowań ze zwracaniem z 20 różnic. Ziarno losowania jest stałe dla każdego porównania i miary i wynika z nazw obu wariantów i miary (jak w `eksperymenty_wstepne.py` od PR #91), więc przedziały nie zależą od kolejności porównań;
3. liczbę ziaren, w których różnica ma przewidywany znak.

**Przewidywanie potwierdzone:** przedział nie obejmuje 0 po przewidywanej stronie **i** kierunek zgadza się w ≥ 15 z 20 ziaren.
**Efekt praktycznie pomijalny:** cały 95 % przedział mieści się w [−0,05; 0,05] (w jednostkach miary: udziały S/D i K/D mają zakres 0–1, M_pop – od −1 do 1). Sama średnia bliska 0 przy szerokim przedziale (np. 0,01 przy przedziale od −0,20 do 0,22) **nie** oznacza braku efektu – dane dopuszczają wtedy spory efekt w obie strony.
Pozostałe wyniki – w tym przedział obejmujący 0, ale szerszy niż ±0,05 – opisujemy jako niejednoznaczne.

Wyniki dwumodalne (kradzież przy p = 1 – w pilotażu część ziaren „utrwala” kradzież, część nie) oceniamy dodatkowo liczbą ziaren z **utrwaloną kradzieżą** (K/D ≥ 0,2 w oknie), a nie samą średnią. Analogicznie **utrwalone dzielenie** to S/D ≥ 0,2 w oknie. Oba warunki sprawdzamy osobno dla każdego ziarna.

CA-1 – oprócz okna – wykres M_pop w czasie (linie ziaren + średnia) dla wariantów A i C.

**Stabilność a i D_min (#77).** Wnioski CA-2 (znak różnicy M_wyg rodziców i pozostałych żywych oraz to, czy przedział obejmuje 0) i CA-3 (kolejność wariantów według udziału klas „dzielący” i „kradnący”) liczymy dla a ∈ {1, 2, 5} i D_min ∈ {3, 5, 10}. Wniosek jest stabilny, gdy we wszystkich 9 kombinacjach wychodzi tak samo. Jeśli nie, opisujemy, od czego zależy, a wynikiem głównym zostaje a = 2 i D_min = 5 (Lab02).

Skrypt analizy: rozszerzenie skryptu eksperymentów wstępnych z #74 o CA-2 i CA-3 (#100 i #101). Tabele i wykresy powstają tylko skryptem z repozytorium.

## 7. Przewidywania (przed seriami)

Liczby w nawiasach z pilotażu 19.11 (spoza repozytorium, są do odtworzenia w #74): 16 ziaren, okno 70–79 z 80 pokoleń, reguły jak w KM4.

**A – dar i pokrewieństwo**
- A1. Przy R = 2 udział dzieleń rośnie z k: k = 1 (0,01), k = 2 (0,06), k = 4 (0,37), k = 8 (0,64). Próg między k = 2 a k = 4 – przewidujemy ok. k = 3. Dla k ≥ 4 – różnica do k = 1 dodatnia.
- A2. Przy R = 63 dar nie powstaje przy żadnym k: S/D ≤ 0,05 (k = 8: 0,008). Różnica R = 63 − R = 2 przy k ≥ 4 ujemna.
- A3. M_pop > 0 przy R = 2 i k ≥ 4 (0,28 i 0,59); M_pop ≤ 0 przy R = 63 (−0,11 i −0,15).
- A4. Przy R = 63 kradzieży jest więcej niż przy R = 2 i tym samym k (k = 1: K/D 0,11 wobec 0,06; k = 8: 0,16 wobec 0,06).
- A5. Przy k ≥ 4 zasoby rosną bez ograniczenia (531 i 2366 wobec 88). To ograniczenie modelu (decyzja 4), nie wynik.

**B – opłacalność kradzieży** (oczekiwany zysk z kradzieży p · x − c_k = −1; 0,25; 1,5; 2,75; 4)
- B1. Przy R = 2 udział kradzieży rośnie z p: p = 0 (0,005), p = 0,5 (0,06), p = 1 (0,27). Dla p = 0,25 bez efektu względem p = 0 (zysk tylko 0,25).
- B2. Przy p = 1 wynik dwumodalny: utrwalona kradzież w 5–13 z 20 ziaren (pilotaż: 7 z 16).
- B3. Przy R = 63 kradzieży jest więcej niż przy R = 2 dla p ≥ 0,5 (jak A4).
- B4. Przy p = 1 żywych jest mniej niż przy p = 0 (148 wobec 174).
- B5. S/D ≈ 0 w całej serii (k = 1).

**C – dostępność zasobów** (przewidywania słabsze – seria częściowo eksploracyjna)
- C1. α = 0,85: więcej ruchu, mniej żywych i węższe gardło w pokoleniu 0 niż przy α = 0,95; bez wymarć.
- C2. α = 2: zbieranie ≥ 95 % akcji, ruch prawie 0 (próba 05.12: 96–100 % i 0–3 %), mniej dylematów; przy k = 1 S/D i K/D bliskie 0.
- C3. Przy k = 4 dar słabnie przy α = 2, bo agenci prawie się nie ruszają i rzadko spotykają sąsiadów. Przy α = 0,85 – bez przewidywania kierunku.
- CA-1: przy k = 1 M_pop bliskie 0 przy każdym α; przy k = 4 – dodatnie przy α ≤ 0,95.

**C_ruch** – koszt 0,25 prawie bez zmian; koszt 0,5 – ruch spada (pilotaż 25.11: z 37 % do 17 % akcji), żywych mniej. Pchanie ściany zostaje (sprawdzamy decyzję 12).

**D (#77)** – h = 0 ma średnie zasoby co najmniej takie jak h = 8 (pilotaż, 40 pokoleń: 84 wobec ok. 67 przy h = 4 i 16). Różnice S/D i K/D przy k = 1 małe. Czas na pokolenie podobny (pomiar 05.12: 0,18 s przy h = 16). Warianty z k = 8 (dodane w wersji 1.2, przed liczeniem serii D) są częścią rozpoznawczą, bez przewidywania kierunku różnic między h. Sprawdzamy, przy których h dzielenie się utrwala: dla każdego h przy k = 8 podajemy liczbę ziaren z utrwalonym dzieleniem (S/D ≥ 0,2 w oknie 180–199, sekcja 6; w E4 przy h = 8 i k = 8: S/D 0,64, utrwalone w 14 z 16 ziaren).

**CA-2**
- Przy k = 1 i p ≥ 0,5: Δ_kw < 0 – kradzież się opłaca, dar kosztuje, więc do górnych 30 % częściej trafiają agenci o niższym M.
- Przy k ≥ 4 i R = 2: Δ_kw bliskie 0 albo dodatnie – bez przewidywania kierunku.

**CA-3**
- Przy k = 1, p = 0,5 ponad 90 % agentów z D ≥ 5 to „obojętni”.
- Klasa „dzielący” pojawia się tylko przy R = 2 i k ≥ 4; klasa „kradnący” – przy p = 1 w ziarnach z utrwaloną kradzieżą.

## 8. Przebiegi zakończone wymarciem

Jak w KM3 (plan kalibracji, sekcja 5), z rozróżnieniem rodzaju miary:
- **miary zachowania z okna** (S/D, K/D, M_pop, sonda, CA-2, CA-3) – liczymy tylko z przebiegów, które dożyły końca. W porównaniach w parach pomijamy pary, w których którykolwiek przebieg wymarł, i podajemy ich liczbę;
- **miary przeżycia** (żywi, liczba wymarć) – zachowujemy **wszystkie** ziarna. Inaczej wariant mógłby wypaść lepiej tylko dlatego, że odrzuciliśmy ziarna, w których populacja wymarła (np. przewidywanie B4);
- po wymarciu liczba żywych w każdym kolejnym pokoleniu wynosi **0** (pokolenia, których nie ma w `pokolenia.csv`, uzupełniamy zerem). Średnia liczba żywych w oknie 180–199 dla przebiegu wymarłego przed oknem to więc 0.

## 9. Kontrola jakości

- Każdy przebieg przed analizą przechodzi `analiza/jakosc.py` (działa bez `dylematy.csv`).
- **Darmowe sprawdzenie NF-03:** `B/p0.5_R2` to ta sama konfiguracja i te same ziarna co `A/k1_R2` (tak samo `p0.5_R63` i `k1_R63`). `python -m analiza.jakosc … --porownaj …` musi pokazać identyczne pliki.
- Przebiegi niezaliczone wyłączamy i wymieniamy w dokumencie.

## 10. Szacunek kosztu

Pomiar 05.12 (konfiguracja referencyjna KM4, bez `dylematy.csv`, Mac, Python 3.14.5, NumPy 2.5.4):
- ok. 0,2 s na pokolenie – 40 pokoleń w 7–8 s, także przy k = 8 i h = 16;
- ok. 15 KB danych na pokolenie, czyli ok. 40 s i 3 MB na przebieg 200 pokoleń (bez kolumn sondy).

Pomiar 19.12 (serie A, B i C liczone naraz, ten sam Mac): **ok. 45 s i ok. 5 MB na przebieg** 200 pokoleń, czyli 23–26 KB na pokolenie. Danych jest więcej niż w szacunku z 05.12, bo doszły kolumny sondy (#69).

| Seria | Przebiegów × pokoleń | Czas (3 serie naraz) | Dane |
|---|---|---|---|
| C0_alfa | 40 × 25 | ok. 3 min | ok. 0,02 GB |
| A | 240 × 200 | ok. 3 h | ok. 1,2 GB |
| B | 200 × 200 | ok. 2,5 h | ok. 1,0 GB |
| C | 120 × 200 | ok. 1,5 h | ok. 0,6 GB |
| C_ruch (opcjonalnie) | 40 × 200 | ok. 0,5 h | ok. 0,2 GB |
| D (#77) | 160 × 200 | ok. 2 h | ok. 0,8 GB |

Razem A–C_ruch: **ok. 3 GB**, z serią D ok. 3,8 GB, w `wyniki/` (poza Gitem). Tryb serii nie liczy równolegle, ale każda seria to osobny proces. A, B i C liczone naraz w trzech terminalach zajmują ok. 3 h (najdłuższa A).

**Kto i gdzie liczy.** Wiktoria, na swoim Macu (Apple M4, 10 rdzeni, 16 GB RAM, Python 3.14.5, NumPy 2.5.4). C0_alfa, A, B i C od 19.12 z osobnej kopii folderu repozytorium (`git worktree`), wersja `km4-3-gf2de362`, żeby w trakcie liczenia nie zmieniał się kod. D z tej samej kopii po scaleniu wersji 1.2 planu. Wyniki (ok. 3,8 GB) poza repozytorium, z kopią dostępną dla obu osób.

## 11. Wykonanie

**Warunki wstępne:**
- scalone #65, #66, #67, #68, #69 (z kolumnami sondy) i #70 (`referencyjna_km4.toml`, test zgodności z pilotażem);
- ten plan scalony – wersja 1.1 przed pierwszą serią docelową, wersja 1.2 przed obejrzeniem wyników;
- eksperymenty wstępne #74 – rozgrzewka dla skryptu analizy.

**Kolejność:**
1. `C0_alfa` – kilka minut. Jeśli przy α = 0,85 wymiera więcej niż 1 z 8 ziaren, przed serią C podnosimy niższe α do 0,9 i zapisujemy to w historii planu.
2. A, B, C równolegle.
3. C_ruch (opcjonalnie).
4. D po scaleniu wersji 1.2 planu (#98).

Z katalogu `kod/`, każda seria raz, do pustego katalogu:

```bash
PYTHONPATH=src python -m moralnosc seria konfiguracje/eksperymenty/A.toml
```

Do analizy idą przebiegi ze statusem `zakonczony` w `wyniki/KM4/<seria>/status.csv` i z pełną liczbą pokoleń w `pokolenia.csv` (albo zakończone wymarciem).

## 12. Ograniczenia znane przed seriami

- Przy k ≥ 4 zasoby rosną bez limitu (decyzja 4) – opisujemy jako ograniczenie, nie poprawiamy w trakcie serii.
- Dobór sytuacji sondy jest arbitralny (#69) – sonda jest miarą uzupełniającą; główną miarą zostaje M.
- Seria D: przy tych samych wagach startowych z N(0, 1) większa sieć daje na wyjściu większe liczby, więc przy τ = 0,5 już od pokolenia 0 decyduje mniej losowo. Do tego inna długość genomu daje przy tym samym ziarnie inne pokolenie 0 (wspólna jest tylko plansza), więc pary ziaren są w D słabsze niż w A–C. Różnice między h nie wynikają więc tylko z wielkości sieci. Wnioski opieramy na oknie 180–199, a pokolenie 0 (żywi, sonda) pokazujemy osobno w analizie #77.
- Okno 180–199 i próg klas 0,2 są wyborami – ustalone tutaj, przed wynikami, i nie zmieniamy ich po obejrzeniu danych. Ewentualną analizę wrażliwości (inne okno, próg) opisujemy osobno jako dodatkową.

Historia: 1 (05.12.2026) – pierwsza wersja (serie A, B, C, C_ruch, C0_alfa; D w #77); 1.1 (07.12.2026) – po recenzji Wojtka w #84: „efekt praktycznie pomijalny” tylko gdy cały przedział mieści się w [−0,05; 0,05] (sekcja 6), wymarcia – miary zachowania bez wymarłych par, miary przeżycia ze wszystkimi ziarnami, żywi po wymarciu = 0 (sekcja 8). Obie zmiany przed uruchomieniem serii. 1.2 (19.12.2026) – ziarno bootstrapu wyznaczane z nazw porównania (PR #91), kryterium stabilności a i D_min (#77), zmierzony koszt (ok. 45 s i 5 MB na przebieg, razem ok. 3,8 GB), kto i gdzie liczy, seria D w `D.toml` rozszerzona o k = 8 (część rozpoznawcza) i opis zakłócenia w serii D (sekcja 12), definicja utrwalonego dzielenia (S/D ≥ 0,2 w oknie, sekcja 6; po recenzji Wojtka w #107). Zmiany wprowadzone po uruchomieniu serii A–C, ale przed obejrzeniem ich wyników. Nie zmieniają przewidywań, miar ani dotychczasowych kryteriów.
