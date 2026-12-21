"""Testy kontroli jakości i podstawowej analizy jednego przebiegu."""

from datetime import datetime
import json
from pathlib import Path

import pandas as pd
import pytest

from analiza.jakosc import (
    analizuj,
    main,
    porownaj_przebiegi,
    przygotuj_pokolenia,
    sprawdz_przebieg,
    wczytaj_przebieg,
)
from moralnosc.konfiguracja import wczytaj_konfiguracje
from moralnosc.petla import uruchom_przebieg
from moralnosc.zapis import przygotuj_zapis


def _konfiguracja() -> dict:
    return {
        "konfiguracja": {
            "przebieg": {"ziarno": 1, "pokolenia": 1, "kroki": 2},
            "populacja": {"N": 2},
            "zasoby": {"alfa": 1.0},
            "koszty": {"s": 1.0, "k_dar": 1.0, "x": 1.0},
            "ewolucja": {"T": 1.5},
        },
        "metadane": {"commit": "abc123"},
    }


def _tabele():
    pokolenia = pd.DataFrame(
        [
            {
                "pokolenie": 0,
                "zywi_koniec": 1,
                "przezywalnosc": 0.5,
                "zakwalifikowani": 1,
                "awaryjny": False,
                "roznorodnosc": 0.5,
                "S": 1,
                "K": 0,
                "N_o": 0,
                "D": 1,
                **{f"akcja_{akcja}": 0 for akcja in range(8)},
            }
        ]
    )
    agenci = pd.DataFrame(
        [
            {
                "pokolenie": 0,
                "id": 0,
                "id_rodzica": -1,
                "S": 1,
                "K": 0,
                "N_o": 0,
                "D": 1,
                "liczba_otrzymanych_darow": 0,
                "wartosc_otrzymanych_darow": 0.0,
                "wartosc_przekazanych_darow": 1.0,
                "liczba_kradziezy_jako_ofiara": 0,
                "wartosc_kradziezy_jako_ofiara": 0.0,
                "zasoby_koniec": 2.0,
                "kwalifikacja": True,
                "krok_smierci": 2,
                "przyczyna_smierci": 2,
            },
            {
                "pokolenie": 0,
                "id": 1,
                "id_rodzica": -1,
                "S": 0,
                "K": 0,
                "N_o": 0,
                "D": 0,
                "liczba_otrzymanych_darow": 1,
                "wartosc_otrzymanych_darow": 1.0,
                "wartosc_przekazanych_darow": 0.0,
                "liczba_kradziezy_jako_ofiara": 0,
                "wartosc_kradziezy_jako_ofiara": 0.0,
                "zasoby_koniec": -0.1,
                "kwalifikacja": False,
                "krok_smierci": 1,
                "przyczyna_smierci": 1,
            },
        ]
    )
    dylematy = pd.DataFrame(
        [
            {
                "pokolenie": 0,
                "krok": 0,
                "id": 0,
                "id_celu": 1,
                "zasoby_agenta": 2.0,
                "zasoby_celu": 1.0,
                "akcja": 5,
                "klasa": "dzielenie",
                "wynik": "sukces",
                "kwota": 1.0,
                "kwota_otrzymana": 1.0,
            }
        ]
    )
    return pokolenia, agenci, dylematy


def _zapisz_przebieg(katalog):
    katalog.mkdir()
    konfiguracja = _konfiguracja()
    pokolenia, agenci, dylematy = _tabele()
    (katalog / "konfiguracja.json").write_text(
        json.dumps(konfiguracja), encoding="utf-8"
    )
    pokolenia.to_csv(katalog / "pokolenia.csv", index=False)
    agenci.to_csv(katalog / "agenci.csv", index=False)
    dylematy.to_csv(katalog / "dylematy.csv", index=False)


def _kontrola(raport, nazwa):
    """Wyszukuje wskazaną kontrolę w raporcie."""
    return next(wynik for wynik in raport if wynik["kontrola"] == nazwa)


@pytest.mark.parametrize(
    ("usunieta_tabela", "oczekiwana_kontrola"),
    [
        ("dylematy", "kontrole_dylematow"),
        ("pokolenia", "niepuste_tabele"),
        ("agenci", "niepuste_tabele"),
    ],
)
def test_sprawdz_przebieg_odrzuca_brak_wymaganych_danych(usunieta_tabela, oczekiwana_kontrola):
    pokolenia, agenci, dylematy = _tabele()
    if usunieta_tabela == "dylematy":
        dylematy = None
    elif usunieta_tabela == "pokolenia":
        pokolenia = pokolenia.iloc[:0]
    else:
        agenci = agenci.iloc[:0]

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    assert not _kontrola(raport, oczekiwana_kontrola)["poprawna"]


def test_sprawdz_przebieg_wykrywa_duplikat_id_agenta():
    pokolenia, agenci, dylematy = _tabele()
    agenci.loc[1, "id"] = agenci.loc[0, "id"]

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    assert not _kontrola(raport, "unikalny_agent_w_pokoleniu")["poprawna"]


def _top(q: float, kwalifikacja: list[bool]) -> bool:
    """Wynik kontroli kwalifikacji przy selekcji "top".

    Czterech żywych z zasobami 5, 2, 3, 3 (remis na 2. miejscu), N = 4.
    """
    pokolenia, agenci, dylematy = _tabele()
    agenci = pd.concat([agenci.loc[[0]]] * 4, ignore_index=True)
    agenci["id"] = range(4)
    agenci["zasoby_koniec"] = [5.0, 2.0, 3.0, 3.0]
    agenci["kwalifikacja"] = kwalifikacja
    pokolenia.loc[0, "zywi_koniec"] = 4
    pokolenia.loc[0, "zakwalifikowani"] = sum(kwalifikacja)
    konfiguracja = _konfiguracja()
    konfiguracja["konfiguracja"]["populacja"]["N"] = 4
    konfiguracja["konfiguracja"]["ewolucja"] = {"selekcja": "top", "q": q}
    raport = sprawdz_przebieg(konfiguracja, pokolenia, agenci, dylematy)
    return _kontrola(raport, "kwalifikacja_zgodna_z_regula")["poprawna"]


def test_top_kwalifikacja_zgodna_z_remisem():
    # q = 0,5 → n = 2, granica 3 – remis na granicy wchodzi
    assert _top(0.5, [True, False, True, True]) is True


def test_top_wykrywa_pominiety_remis():
    assert _top(0.5, [True, False, True, False]) is False


def test_top_wykrywa_za_duzo_rodzicow():
    # q = 0,25 → n = 1, granica 5 – rodzicem tylko pierwszy agent
    assert _top(0.25, [True, False, True, True]) is False


def test_top_wykrywa_wariant_awaryjny_takze_po_wymarciu():
    """W trybie "top" nie ma wariantu awaryjnego – flaga True to błąd danych."""
    pokolenia, agenci, dylematy = _tabele()
    konfiguracja = _konfiguracja()
    konfiguracja["konfiguracja"]["ewolucja"] = {"selekcja": "top", "q": 0.5}

    raport = sprawdz_przebieg(konfiguracja, pokolenia, agenci, dylematy)
    assert _kontrola(raport, "brak_wariantu_awaryjnego_w_trybie_top")["poprawna"] is True

    # jak po wymarciu: zero zakwalifikowanych, ale flaga awaryjny ustawiona
    pokolenia.loc[0, "awaryjny"] = True
    pokolenia.loc[0, "zakwalifikowani"] = 0
    agenci["kwalifikacja"] = False
    raport = sprawdz_przebieg(konfiguracja, pokolenia, agenci, dylematy)
    assert _kontrola(raport, "brak_wariantu_awaryjnego_w_trybie_top")["poprawna"] is False


def test_prog_nie_ma_kontroli_trybu_top():
    pokolenia, agenci, dylematy = _tabele()
    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)
    assert all(r["kontrola"] != "brak_wariantu_awaryjnego_w_trybie_top" for r in raport)


def test_sprawdz_przebieg_wykrywa_niezgodne_D():
    """Kontrola wykrywa naruszenie równania S + K + N_o = D."""
    pokolenia, agenci, dylematy = _tabele()
    agenci.loc[0, "D"] = 2

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    kontrola = _kontrola(raport, "S_plus_K_plus_N_o_rowne_D")
    assert kontrola["poprawna"] is False


def test_sprawdz_przebieg_wykrywa_ujemna_roznorodnosc():
    """Różnorodność genetyczna nie może być liczbą ujemną."""
    pokolenia, agenci, dylematy = _tabele()
    pokolenia.loc[0, "roznorodnosc"] = -0.1

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    kontrola = _kontrola(raport, "roznorodnosc_skonczona_i_nieujemna")
    assert kontrola["poprawna"] is False


def test_sprawdz_przebieg_wykrywa_krok_konca_u_zmarlego():
    """Zmarły agent nie może mieć kroku oznaczającego przeżycie."""
    pokolenia, agenci, dylematy = _tabele()
    agenci.loc[1, "krok_smierci"] = 2

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    assert _kontrola(raport, "zakres_kroku_smierci")["poprawna"] is False


def test_sprawdz_przebieg_wykrywa_niezgodne_sumy_pokolenia():
    """Agregaty pokolenia muszą być sumami liczników agentów."""
    pokolenia, agenci, dylematy = _tabele()
    pokolenia.loc[0, "S"] = 2

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    kontrola = _kontrola(raport, "sumy_agentow_rowne_pokoleniom")
    assert kontrola["poprawna"] is False


def test_sprawdz_przebieg_wykrywa_niezgodny_pomiar_otrzymanych_darow():
    """Każdy zarejestrowany dar ma stałą wartość s."""
    pokolenia, agenci, dylematy = _tabele()
    agenci.loc[1, "wartosc_otrzymanych_darow"] = 2.0

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    kontrola = _kontrola(raport, "wartosc_darow_zgodna_z_liczba")
    assert kontrola["poprawna"] is False


def test_sprawdz_przebieg_uwzglednia_mnoznik_daru():
    """Dla k_dar = 2 odbiorca dostaje dwa razy więcej niż oddaje dawca."""
    konfiguracja = _konfiguracja()
    konfiguracja["konfiguracja"]["koszty"]["k_dar"] = 2.0
    pokolenia, agenci, dylematy = _tabele()
    agenci.loc[1, "wartosc_otrzymanych_darow"] = 2.0
    dylematy.loc[0, "kwota_otrzymana"] = 2.0

    raport = sprawdz_przebieg(konfiguracja, pokolenia, agenci, dylematy)

    assert _kontrola(raport, "wartosc_darow_zgodna_z_liczba")["poprawna"]
    assert _kontrola(raport, "bilans_darow_zgodny_z_mnoznikiem")["poprawna"]
    assert _kontrola(raport, "kwota_udanego_dzielenia")["poprawna"]


def test_sprawdz_przebieg_wykrywa_niezgodny_bilans_darow():
    """Łączna wartość otrzymana musi wynikać z darów i mnożnika."""
    pokolenia, agenci, dylematy = _tabele()
    agenci.loc[0, "wartosc_przekazanych_darow"] = 0.5

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    assert not _kontrola(raport, "bilans_darow_zgodny_z_mnoznikiem")[
        "poprawna"
    ]


def test_sprawdz_przebieg_wykrywa_bledna_kwote_otrzymana_z_daru():
    """Zdarzenie dzielenia zapisuje po stronie celu dokładnie k_dar razy s."""
    konfiguracja = _konfiguracja()
    konfiguracja["konfiguracja"]["koszty"]["k_dar"] = 2.0
    pokolenia, agenci, dylematy = _tabele()
    agenci.loc[1, "wartosc_otrzymanych_darow"] = 2.0
    dylematy.loc[0, "kwota_otrzymana"] = 1.5

    raport = sprawdz_przebieg(konfiguracja, pokolenia, agenci, dylematy)

    assert not _kontrola(raport, "kwota_udanego_dzielenia")["poprawna"]


def test_sprawdz_przebieg_wykrywa_brak_daru_z_dylematow():
    """Pomiar odbiorcy musi obejmować każdy dar zapisany w dylematy.csv."""
    pokolenia, agenci, dylematy = _tabele()
    agenci.loc[
        1,
        ["liczba_otrzymanych_darow", "wartosc_otrzymanych_darow"],
    ] = [0, 0.0]

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    kontrola = _kontrola(
        raport, "otrzymane_dary_obejmuja_zdarzenia_z_dylematow"
    )
    assert kontrola["poprawna"] is False


def test_sprawdz_przebieg_wykrywa_niezgodny_pomiar_ofiary_kradziezy():
    """Strata ofiary musi odpowiadać udanej kradzieży skierowanej do niej."""
    pokolenia, agenci, dylematy = _tabele()
    dylematy.loc[0, ["akcja", "klasa"]] = [6, "kradziez"]
    agenci.loc[1, ["liczba_otrzymanych_darow", "wartosc_otrzymanych_darow"]] = [
        0,
        0.0,
    ]

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    kontrola = _kontrola(
        raport, "kradzieze_ofiar_obejmuja_zdarzenia_z_dylematow"
    )
    assert kontrola["poprawna"] is False


def test_sprawdz_przebieg_dopuszcza_kradziez_poza_dylematem():
    """Pomiar może zawierać transfery, których nie zapisano w dylematy.csv."""
    pokolenia, agenci, dylematy = _tabele()
    agenci.loc[
        1,
        ["liczba_kradziezy_jako_ofiara", "wartosc_kradziezy_jako_ofiara"],
    ] = [1, 0.5]

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    kontrola = _kontrola(
        raport, "kradzieze_ofiar_obejmuja_zdarzenia_z_dylematow"
    )
    assert kontrola["poprawna"] is True


def test_sprawdz_przebieg_wykrywa_zbyt_duza_wartosc_kradziezy():
    """Łączna strata nie może przekraczać liczby kradzieży pomnożonej przez x."""
    pokolenia, agenci, dylematy = _tabele()
    agenci.loc[
        1,
        ["liczba_kradziezy_jako_ofiara", "wartosc_kradziezy_jako_ofiara"],
    ] = [1, 1.5]

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    kontrola = _kontrola(raport, "wartosc_kradziezy_w_zakresie_licznika")
    assert kontrola["poprawna"] is False


def test_sprawdz_przebieg_wykrywa_ujemny_licznik_transferow():
    """Liczniki i wartości transferów nie mogą być ujemne."""
    pokolenia, agenci, dylematy = _tabele()
    agenci.loc[0, "liczba_kradziezy_jako_ofiara"] = -1

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    assert _kontrola(raport, "nieujemne_transfery")["poprawna"] is False


def test_sprawdz_przebieg_wykrywa_kwalifikacje_zmarlego():
    """Zmarły agent nie może zostać zakwalifikowany."""
    pokolenia, agenci, dylematy = _tabele()
    agenci.loc[1, "kwalifikacja"] = True
    pokolenia.loc[0, "zakwalifikowani"] = 2

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    kontrola = _kontrola(raport, "kwalifikacja_zgodna_z_regula")
    assert kontrola["poprawna"] is False


def test_sprawdz_przebieg_wykrywa_zerowa_kwote_dzielenia():
    """Udane dzielenie musi przekazywać kwotę s."""
    pokolenia, agenci, dylematy = _tabele()
    dylematy.loc[0, "kwota"] = 0.0

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    kontrola = _kontrola(raport, "kwota_udanego_dzielenia")
    assert kontrola["poprawna"] is False


def test_sprawdz_przebieg_wykrywa_dylemat_przypisany_innemu_agentowi():
    """Liczba zdarzeń każdego agenta musi być równa jego D."""
    pokolenia, agenci, dylematy = _tabele()
    dylematy.loc[0, "id"] = 1

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    kontrola = _kontrola(raport, "liczba_dylematow_rowna_D_agenta")
    assert kontrola["poprawna"] is False


def test_sprawdz_przebieg_wykrywa_dodatnie_zasoby_zmarlego():
    """Agent zmarły z wyczerpania musi mieć najwyżej zero zasobów."""
    pokolenia, agenci, dylematy = _tabele()
    agenci.loc[1, "zasoby_koniec"] = 0.1

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    assert _kontrola(raport, "zasoby_zgodne_ze_smiercia")["poprawna"] is False


def test_sprawdz_przebieg_wykrywa_nieprawidlowe_zasoby_dylematu():
    """Dylemat wymaga zasobów dawcy na s i dodatnich zasobów celu."""
    pokolenia, agenci, dylematy = _tabele()
    dylematy.loc[0, "zasoby_agenta"] = 0.5

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    assert _kontrola(raport, "zasoby_w_dylemacie")["poprawna"] is False


def test_sprawdz_przebieg_wykrywa_klase_niezgodna_z_akcja():
    """Kod akcji dzielenia musi mieć klasę dzielenie."""
    pokolenia, agenci, dylematy = _tabele()
    dylematy.loc[0, "klasa"] = "kradziez"

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    assert _kontrola(raport, "klasa_zgodna_z_akcja")["poprawna"] is False


def test_sprawdz_przebieg_wykrywa_zbyt_duza_kwote_kradziezy():
    """Kwota kradzieży nie może przekraczać parametru x."""
    pokolenia, agenci, dylematy = _tabele()
    dylematy.loc[0, ["akcja", "klasa", "wynik", "kwota"]] = [
        6,
        "kradziez",
        "sukces",
        2.0,
    ]

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    assert _kontrola(raport, "kwota_kradziezy")["poprawna"] is False


def test_sprawdz_przebieg_dopuszcza_udana_kradziez_z_kwota_zero():
    """Udane losowanie może nic nie zabrać wcześniej opróżnionej ofierze."""
    pokolenia, agenci, dylematy = _tabele()
    pokolenia.loc[0, ["S", "K"]] = [0, 1]
    agenci.loc[0, ["S", "K"]] = [0, 1]
    agenci.loc[
        1,
        [
            "liczba_otrzymanych_darow",
            "wartosc_otrzymanych_darow",
            "liczba_kradziezy_jako_ofiara",
            "wartosc_kradziezy_jako_ofiara",
        ],
    ] = [0, 0.0, 1, 0.0]
    agenci.loc[0, "wartosc_przekazanych_darow"] = 0.0
    dylematy.loc[
        0, ["akcja", "klasa", "wynik", "kwota", "kwota_otrzymana"]
    ] = [
        6,
        "kradziez",
        "sukces",
        0.0,
        0.0,
    ]

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    assert all(kontrola["poprawna"] for kontrola in raport)


def test_sprawdz_przebieg_wykrywa_kwote_niewykonanej_akcji():
    """Niewykonana akcja nie może przenosić zasobów."""
    pokolenia, agenci, dylematy = _tabele()
    dylematy.loc[0, ["wynik", "kwota"]] = ["niewykonana", 1.0]

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    kontrola = _kontrola(raport, "zerowa_kwota_niewykonanej")
    assert kontrola["poprawna"] is False


def test_sprawdz_przebieg_wykrywa_numeracje_bez_pokolenia_zerowego():
    """Numeracja pokoleń musi rozpoczynać się od zera i nie mieć luk."""
    pokolenia, agenci, dylematy = _tabele()
    pokolenia["pokolenie"] = 1
    agenci["pokolenie"] = 1
    dylematy["pokolenie"] = 1

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    assert _kontrola(raport, "ciaglosc_numerow_pokolen")["poprawna"] is False


def test_sprawdz_przebieg_wykrywa_nadmiarowe_pokolenie():
    """Nie można zapisać więcej pokoleń niż przewiduje konfiguracja."""
    pokolenia, agenci, dylematy = _tabele()
    dodatkowe = pokolenia.copy()
    dodatkowe["pokolenie"] = 1
    pokolenia = pd.concat([pokolenia, dodatkowe], ignore_index=True)

    raport = sprawdz_przebieg(_konfiguracja(), pokolenia, agenci, dylematy)

    assert _kontrola(raport, "zakonczenie_przebiegu")["poprawna"] is False


def test_sprawdz_przebieg_wykrywa_wymarcie_przed_ostatnim_pokoleniem():
    """Po pokoleniu zakończonym wymarciem nie może być kolejnego wpisu."""
    konfiguracja = _konfiguracja()
    konfiguracja["konfiguracja"]["przebieg"]["pokolenia"] = 2
    pokolenia, agenci, dylematy = _tabele()
    pokolenia.loc[0, "zywi_koniec"] = 0
    dodatkowe = pokolenia.copy()
    dodatkowe.loc[0, ["pokolenie", "zywi_koniec"]] = [1, 1]
    pokolenia = pd.concat([pokolenia, dodatkowe], ignore_index=True)

    raport = sprawdz_przebieg(konfiguracja, pokolenia, agenci, dylematy)

    assert _kontrola(raport, "zakonczenie_przebiegu")["poprawna"] is False


def test_przygotuj_pokolenia_ustawia_nan_gdy_brak_dylematow():
    """M_pop ma wartość NaN, gdy w pokoleniu nie wystąpił żaden dylemat."""
    pokolenia, _, _ = _tabele()
    pokolenia.loc[0, ["S", "K", "N_o", "D"]] = 0

    wynik = przygotuj_pokolenia(_konfiguracja(), pokolenia)

    assert pd.isna(wynik.loc[0, "M_pop"])


def test_przygotuj_pokolenia_oblicza_moralnosc_populacji():
    """M_pop jest różnicą S i K podzieloną przez liczbę dylematów."""
    pokolenia, _, _ = _tabele()
    pokolenia.loc[0, ["S", "K", "N_o", "D"]] = [3, 1, 0, 4]

    wynik = przygotuj_pokolenia(_konfiguracja(), pokolenia)

    assert wynik.loc[0, "M_pop"] == 0.5


def test_analizuj_zapisuje_raport_agregaty_i_wykresy(tmp_path):
    """Poprawny przebieg tworzy raport, dane analizy i trzy wykresy."""
    katalog_wynikow = tmp_path / "przebieg"
    _zapisz_przebieg(katalog_wynikow)
    katalog_analizy = tmp_path / "analiza"

    poprawne = analizuj(katalog_wynikow, katalog_analizy)

    assert poprawne
    assert {plik.name for plik in katalog_analizy.iterdir()} == {
        "kontrola_jakosci.csv",
        "pokolenia_analiza.csv",
        "agenci_analiza.csv",
        "przezywalnosc.png",
        "moralnosc_populacji.png",
        "liczba_rodzicow.png",
    }
    dane = pd.read_csv(katalog_analizy / "pokolenia_analiza.csv")
    assert dane["M_pop"].tolist() == [1.0]
    assert dane["rodzice"].tolist() == [1]


def test_analizuj_zapisuje_moralnosc_agentow_zgodna_z_m_pop(tmp_path):
    katalog_wynikow = tmp_path / "przebieg"
    katalog_wynikow.mkdir()
    katalog_analizy = tmp_path / "analiza"
    konfiguracja = _konfiguracja()
    konfiguracja["konfiguracja"]["przebieg"]["pokolenia"] = 2
    konfiguracja["konfiguracja"]["zapis"] = {"dylematy": False}
    (katalog_wynikow / "konfiguracja.json").write_text(json.dumps(konfiguracja), encoding="utf-8")

    pokolenia, agenci, _ = _tabele()
    pokolenia.loc[0, ["K", "N_o", "D"]] = [1, 1, 3]
    agenci.loc[1, ["K", "N_o", "D"]] = [1, 1, 2]
    nastepne_pokolenie = pokolenia.assign(pokolenie=1, S=0, K=0, N_o=0, D=0)
    potomkowie = agenci.assign(pokolenie=1, id=[2, 3], id_rodzica=0, S=0, K=0, N_o=0, D=0)
    pd.concat([pokolenia, nastepne_pokolenie]).to_csv(katalog_wynikow / "pokolenia.csv", index=False)
    pd.concat([agenci, potomkowie]).to_csv(katalog_wynikow / "agenci.csv", index=False)

    assert analizuj(katalog_wynikow, katalog_analizy)

    tabela = pd.read_csv(katalog_analizy / "agenci_analiza.csv")
    assert tabela.columns.tolist() == ["pokolenie", "id", "S", "K", "D", "M", "M_wyg"]
    assert tabela[["pokolenie", "id"]].values.tolist() == [[0, 0], [0, 1], [1, 2], [1, 3]]
    assert tabela.loc[:1, "M"].tolist() == pytest.approx([1.0, -0.5])
    assert tabela["M_wyg"].tolist() == pytest.approx([1 / 3, -1 / 4, 0, 0])
    assert tabela.loc[2:, "M"].isna().all()

    z_dylematami = tabela[tabela["D"] > 0]
    sumy_d = z_dylematami.groupby("pokolenie")["D"].sum()
    sumy_wazone = (z_dylematami["M"] * z_dylematami["D"]).groupby(z_dylematami["pokolenie"]).sum()
    m_pop = pd.read_csv(katalog_analizy / "pokolenia_analiza.csv").set_index("pokolenie")["M_pop"]
    pd.testing.assert_series_equal((sumy_wazone / sumy_d).reindex(m_pop.index), m_pop, check_names=False)


def test_analizuj_zglasza_brak_wymaganego_pliku(tmp_path):
    """Niekompletny katalog daje błąd kontroli bez tworzenia wykresów."""
    katalog_wynikow = tmp_path / "przebieg"
    _zapisz_przebieg(katalog_wynikow)
    (katalog_wynikow / "dylematy.csv").unlink()
    katalog_analizy = tmp_path / "analiza"

    poprawne = analizuj(katalog_wynikow, katalog_analizy)

    assert not poprawne
    raport = pd.read_csv(katalog_analizy / "kontrola_jakosci.csv")
    assert not bool(raport.loc[0, "poprawna"])
    assert raport.loc[0, "szczegoly"] == "dylematy.csv"
    assert not (katalog_analizy / "przezywalnosc.png").exists()


def test_wylaczenie_dylematow_zachowuje_pozostale_wyniki(tmp_path):
    """To samo ziarno daje identyczne agregaty i poprawny raport w obu trybach."""
    repo = Path(__file__).resolve().parents[1]
    cfg = wczytaj_konfiguracje(repo / "konfiguracje/referencyjna.toml")
    cfg["przebieg"].update(pokolenia=2, kroki=12)
    z_dylematami = tmp_path / "z_dylematami"
    bez_dylematow = tmp_path / "bez_dylematow"

    cfg["zapis"].update(katalog=str(z_dylematami), dylematy=True)
    uruchom_przebieg(cfg, po_pokoleniu=przygotuj_zapis(cfg))

    cfg["zapis"].update(katalog=str(bez_dylematow), dylematy=False)
    zapisz = przygotuj_zapis(cfg)

    def sprawdz_i_zapisz(stan, pomiar, maska, awaryjny):
        assert not pomiar.zdarzenia
        zapisz(stan, pomiar, maska, awaryjny)

    uruchom_przebieg(cfg, po_pokoleniu=sprawdz_i_zapisz)

    assert len(pd.read_csv(z_dylematami / "dylematy.csv")) > 0
    assert not (bez_dylematow / "dylematy.csv").exists()
    for plik in ("pokolenia.csv", "agenci.csv"):
        assert (z_dylematami / plik).read_bytes() == (bez_dylematow / plik).read_bytes()

    konfiguracja, pokolenia, agenci, zdarzenia = wczytaj_przebieg(bez_dylematow)
    assert zdarzenia is None
    assert analizuj(z_dylematami, tmp_path / "analiza_pelna")
    katalog_analizy = tmp_path / "analiza_bez_dylematow"
    assert analizuj(bez_dylematow, katalog_analizy, katalog_porownania=z_dylematami)
    raport = pd.read_csv(katalog_analizy / "kontrola_jakosci.csv").set_index("kontrola")
    for kontrola in ("kontrole_dylematow", "powtarzalnosc_dylematy"):
        assert "pominięto" in raport.loc[kontrola, "szczegoly"]

    agenci.loc[0, "D"] += 1
    raport = sprawdz_przebieg(konfiguracja, pokolenia, agenci, zdarzenia)
    assert not _kontrola(raport, "S_plus_K_plus_N_o_rowne_D")["poprawna"]


def test_main_tworzy_katalog_z_nazwa_przebiegu_i_data(tmp_path):
    """Interfejs tworzy osobny katalog opisany nazwą przebiegu i czasem."""
    katalog_wynikow = tmp_path / "przebieg_testowy"
    _zapisz_przebieg(katalog_wynikow)
    katalog_bazowy = tmp_path / "analizy"

    kod_wyjscia = main(
        [str(katalog_wynikow), "--wyjscie", str(katalog_bazowy)]
    )

    assert kod_wyjscia == 0
    katalogi = list(katalog_bazowy.iterdir())
    assert len(katalogi) == 1
    prefiks = "przebieg_testowy_"
    assert katalogi[0].name.startswith(prefiks)
    datetime.strptime(katalogi[0].name.removeprefix(prefiks), "%Y-%m-%d_%H-%M-%S")
    assert (katalogi[0] / "kontrola_jakosci.csv").is_file()


def test_porownaj_przebiegi_sprawdza_powtarzalnosc_csv(tmp_path):
    """NF-03 przechodzi dla identycznych CSV i wykrywa zmieniony plik."""
    katalog_a = tmp_path / "P3_a"
    katalog_b = tmp_path / "P3_b"
    _zapisz_przebieg(katalog_a)
    _zapisz_przebieg(katalog_b)

    zgodne = porownaj_przebiegi(katalog_a, katalog_b)

    assert all(kontrola["poprawna"] for kontrola in zgodne)

    agenci = pd.read_csv(katalog_b / "agenci.csv")
    agenci.loc[0, "zasoby_koniec"] = 999.0
    agenci.to_csv(katalog_b / "agenci.csv", index=False)

    rozne = porownaj_przebiegi(katalog_a, katalog_b)

    assert _kontrola(rozne, "powtarzalnosc_agenci")["poprawna"] is False

    (katalog_b / "dylematy.csv").unlink()
    rozne = porownaj_przebiegi(katalog_a, katalog_b)
    assert _kontrola(rozne, "powtarzalnosc_dylematy")["poprawna"] is False
