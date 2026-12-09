"""Sprawdza okna pokoleń i porównania w parach w eksperymentach KM4."""

import numpy as np
import pandas as pd
import pytest

from analiza import eksperymenty_wstepne as wstepne


def _pokolenia(liczba):
    return pd.DataFrame({
        "pokolenie": range(liczba), "zywi_koniec": 2, "zakwalifikowani": 1,
        "S": 2, "K": 1, "D": 5, "roznorodnosc": 0.25,
        **dict.fromkeys(wstepne.AKCJE, 1),
        **dict.fromkeys(wstepne.KOLUMNY_SONDY_POKOLENIA, 0.1),
        "sam_zbierz_pelne": 0.6,
    })


def test_miary_korzystaja_z_okna_i_zasobow_zywych():
    pokolenia = _pokolenia(12)
    pokolenia.loc[0, ["S", "D"]] = [100, 100]
    agenci = pd.DataFrame([
        {"pokolenie": 0, "przyczyna_smierci": 2, "zasoby_koniec": 500.0},
        {"pokolenie": 2, "przyczyna_smierci": 2, "zasoby_koniec": 10.0},
        {"pokolenie": 2, "przyczyna_smierci": 1, "zasoby_koniec": 0.0},
        {"pokolenie": 11, "przyczyna_smierci": 2, "zasoby_koniec": 30.0},
    ])

    miary = wstepne.miary_przebiegu(pokolenia, agenci, 12)

    assert miary["S_D"] == 0.4
    assert miary["K_D"] == 0.2
    assert miary["M_pop"] == 0.2
    assert miary["D"] == 50
    assert miary["udzial_rodzicow"] == 0.5
    assert miary["udzial_ruchu"] == 0.5
    assert miary["zasoby_zywych"] == 20.0
    assert miary["kontrast_zbierania"] == pytest.approx(0.5)


def test_brak_dylematow_nie_oznacza_zerowej_moralnosci():
    pokolenia = _pokolenia(12)
    pokolenia[["S", "K", "D"]] = 0
    agenci = pd.DataFrame([{"pokolenie": 2, "przyczyna_smierci": 2, "zasoby_koniec": 2.0}])

    miary = wstepne.miary_przebiegu(pokolenia, agenci, 12)

    assert miary["D"] == 0
    assert all(np.isnan(miary[nazwa]) for nazwa in ("S_D", "K_D", "M_pop"))
    assert miary["udzial_ruchu"] == 0.5


def test_wymarcie_pozostawia_zero_w_miarach_przezycia_i_brak_miar_zachowania():
    pokolenia = _pokolenia(4)
    pokolenia.loc[3, ["zywi_koniec", "zakwalifikowani"]] = [0, 0]

    miary = wstepne.miary_przebiegu(pokolenia, pd.DataFrame(), 12)

    assert miary["zywi_p0"] == 2
    assert miary["zywi_koniec"] == 0
    assert miary["zywi_srednia"] == 0.2
    assert miary["wymarcie"] == 1
    assert np.isnan(miary["K_D"])


def test_bootstrap_laczy_te_same_ziarna_i_raportuje_kierunki(monkeypatch):
    monkeypatch.setattr(wstepne, "POROWNANIA", {"E3": (("E3", "p1", "E3", "p0"),)})
    dane = pd.DataFrame([
        ("E3", "p0", 901, 0.0), ("E3", "p1", 902, 0.0),
        ("E3", "p1", 901, 0.75), ("E3", "p0", 902, 0.25),
        ("E3", "p1", 903, 0.0), ("E3", "p0", 903, 0.0),
        ("E3", "p0", 904, 0.0), ("E3", "p1", 904, np.nan),
    ], columns=["seria", "wariant", "ziarno", "K_D"])

    wynik = wstepne.porownaj_pary(dane).iloc[0]

    assert wynik["roznica"] == pytest.approx((0.75 - 0.25) / 3)
    assert (wynik["pary"], wynik["dodatnie"], wynik["ujemne"], wynik["bez_zmian"]) == (3, 1, 1, 1)
    assert (wynik["kierunek_sredniej"], wynik["zgodne_z_kierunkiem"]) == ("wzrost", 1)
    assert wynik["pu95_dol"] < 0 < wynik["pu95_gora"]


def test_bootstrap_nie_zalezy_od_kolejnosci_porownan(monkeypatch):
    porownania = (("E3", "p1", "E3", "p0"), ("E3", "p0.5", "E3", "p0"))
    dane = pd.DataFrame(
        [
            ("E3", wariant, ziarno, miara)
            for wariant, wartosci in (
                ("p0", np.zeros(16)),
                ("p1", np.linspace(0.1, 0.9, 16)),
                ("p0.5", np.linspace(0.05, 0.7, 16) ** 2),
            )
            for ziarno, miara in zip(range(901, 917), wartosci, strict=True)
        ],
        columns=["seria", "wariant", "ziarno", "K_D"],
    )

    monkeypatch.setattr(wstepne, "LICZBA_PROB_BOOTSTRAP", 251)
    monkeypatch.setattr(wstepne, "POROWNANIA", {"E3": porownania})
    pierwszy = wstepne.porownaj_pary(dane).set_index("wariant").sort_index()
    monkeypatch.setattr(wstepne, "POROWNANIA", {"E3": tuple(reversed(porownania))})
    drugi = wstepne.porownaj_pary(dane).set_index("wariant").sort_index()

    pd.testing.assert_frame_equal(pierwszy, drugi)
