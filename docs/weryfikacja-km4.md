# Weryfikacja wymagań niefunkcjonalnych KM4

| Wymaganie | Sprawdzenie | Wynik lokalny |
|---|---|---|
| NF-03 | Dwa przebiegi po 3 pokolenia z tym samym ziarnem, wyborem softmax i mutacją | `pokolenia.csv`, `agenci.csv` i `dylematy.csv` identyczne bajt w bajt. |
| NF-04 | Zestawienie parametrów z testami walidacji | Błędny typ jest odrzucany dla każdego z 32 kluczy. Dodatkowe przypadki sprawdzają zakresy, wartości domyślne i zależności między parametrami. |
| NF-05 | `Ctrl+C` po zapisie pokolenia i w trakcie zapisu następnego, a także nagłe zakończenie procesu potomnego | Po `Ctrl+C` pozostały pełne pokolenia i status `przerwany`. Po nagłym wyjściu proces pozostawił status `w_toku`, a `pokolenia.csv` wskazał ostatnie w pełni zapisane pokolenie. |
| NF-08 | Odczyt wyników z włączonym i wyłączonym zapisem dylematów | Pandas wczytał dostępne CSV z oczekiwanymi nagłówkami i typami, także w kolumnach sondy. Odczyt `konfiguracja.json` potwierdził ustawienia przebiegu. |

NF-03, NF-05 i NF-08 są w [testach wymagań niefunkcjonalnych](../tests/test_wymagania_niefunkcjonalne.py).

## NF-04. Parametry i testy walidacji

Każdy klucz w tabeli ma osobny przypadek w `test_odrzuca_niepoprawny_typ`.
Test `test_nf04_kazdy_parametr_ma_przypadek_blednego_typu` porównuje listę
przypadków ze schematem. Poniżej zestawiono dodatkowe sprawdzenia z
[testów konfiguracji](../tests/test_konfiguracja.py) i [testów serii](../tests/test_seria.py).

| Sekcja | Klucze sprawdzane pod kątem typu | Dodatkowe sprawdzenia |
|---|---|---|
| `przebieg` | `ziarno`, `pokolenia`, `kroki` | Zakresy wszystkich trzech wartości i wymagane ziarno. |
| `plansza`, `populacja` | `H`, `W`, `N` | Minimalne wymiary, dodatnie `N`, wartość domyślna i limit `N <= H * W`. |
| `zasoby` | `c_min`, `c_max`, `alfa` | Nieujemne `c_min` i `alfa`, skończona `alfa` oraz `c_min <= c_max`. |
| `obserwacje` | `skala`, `skala_pol`, `skala_agentow` | Dodatnie skale, uzupełnianie brakujących wartości i zastosowanie skal po nałożeniu wariantu serii. |
| `koszty` | `m`, `ruch`, `s`, `k_dar`, `c_k`, `p`, `x` | Zakresy wszystkich wartości, domyślne `ruch` i `k_dar` oraz ostrzeżenie przy niedodatnim oczekiwanym zysku z kradzieży. |
| `siec` | `tryb`, `tau`, `h` | Dozwolone tryby, wymagane `tau` dla softmax, zakresy `tau` i `h` oraz wartości domyślne. |
| `ewolucja` | `selekcja`, `T`, `q`, `E0`, `r`, `sigma`, `w_max`, `R` | Reguła domyślna, obowiązkowe `T` dla `prog` i `q` dla `top`, zakresy liczbowe i domyślne `r = "auto"`. |
| `zapis` | `katalog`, `dylematy` | Wymagany katalog, domyślny zapis dylematów i wykonanie serii w obu trybach zapisu. |
