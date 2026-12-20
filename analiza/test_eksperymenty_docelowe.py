"""Okno, pary ziaren, wymarcia i ocena przewidywań w analizie serii docelowych (#100)."""

import numpy as np
import pandas as pd
import pytest

from analiza import eksperymenty_docelowe as docelowe
from analiza import eksperymenty_wstepne as wstepne
from moralnosc.pomiar import PRZYCZYNA_KONIEC_POKOLENIA
from moralnosc.seria import wczytaj_serie


@pytest.fixture(autouse=True)
def _mniej_losowan(monkeypatch):
    monkeypatch.setattr(wstepne, "LICZBA_PROB_BOOTSTRAP", 500)


def _pokolenia(liczba):
    return pd.DataFrame({
        "pokolenie": range(liczba), "zywi_koniec": 2, "zakwalifikowani": 1,
        "S": 1, "K": 0, "D": 10, "roznorodnosc": 0.25,
        **dict.fromkeys(wstepne.AKCJE, 1),
        **dict.fromkeys(wstepne.KOLUMNY_SONDY_POKOLENIA, 0.1),
    })


def test_okno_obejmuje_pokolenia_180_199():
    pokolenia = _pokolenia(200)
    pokolenia.loc[179, ["S", "D"]] = [1000, 1000]
    pokolenia.loc[180, ["S", "D"]] = [10, 10]
    agenci = pd.DataFrame([
        {"pokolenie": 199, "przyczyna_smierci": PRZYCZYNA_KONIEC_POKOLENIA, "zasoby_koniec": 5.0},
    ])

    miary = wstepne.miary_przebiegu(pokolenia, agenci, 200, docelowe.OKNO)

    assert miary["D"] == 19 * 10 + 10
    assert miary["S_D"] == pytest.approx((19 * 1 + 10) / 200)


def test_wymarle_pary_odpadaja_z_miar_zachowania_ale_nie_z_przezycia():
    dane = pd.DataFrame([
        ("A", "k4_R2", 1001, 0.5, 100.0), ("A", "k1_R2", 1001, 0.1, 120.0),
        ("A", "k4_R2", 1002, np.nan, 0.0), ("A", "k1_R2", 1002, 0.1, 110.0),
        ("A", "k4_R2", 1003, 0.3, 90.0), ("A", "k1_R2", 1003, 0.0, 100.0),
    ], columns=["seria", "wariant", "ziarno", "S_D", "zywi_srednia"])

    pary = wstepne.porownaj_pary(dane, {"A": (("A", "k4_R2", "A", "k1_R2"),)}).set_index("miara")

    assert pary.loc["S_D", "pary"] == 2
    assert pary.loc["S_D", "roznica"] == pytest.approx((0.4 + 0.3) / 2)
    assert pary.loc["zywi_srednia", "pary"] == 3
    assert pary.loc["zywi_srednia", "roznica"] == pytest.approx((-20 - 110 - 10) / 3)


@pytest.mark.parametrize(
    "srednia,dol,gora,zgodne,kierunek,oczekiwana",
    [
        (0.30, 0.10, 0.50, 15, "+", "potwierdzone"),
        (0.30, 0.10, 0.50, 14, "+", "niejednoznaczne"),
        (0.01, -0.20, 0.22, 10, "+", "niejednoznaczne"),
        (0.01, -0.04, 0.05, 11, "+", "pomijalne"),
        (-0.30, -0.50, -0.10, 18, "-", "potwierdzone"),
        (0.00, -0.03, 0.03, 0, "0", "pomijalne"),
    ],
)
def test_ocena_wedlug_sekcji_6_planu(srednia, dol, gora, zgodne, kierunek, oczekiwana):
    assert docelowe.ocen(srednia, dol, gora, zgodne, kierunek, 15)[0] == oczekiwana


def test_efekt_w_przeciwna_strone_nie_jest_potwierdzeniem():
    ocena, uwaga = docelowe.ocen(-0.3, -0.5, -0.1, 18, "+", 15)

    assert ocena == "niejednoznaczne"
    assert uwaga == "przedział po przeciwnej stronie"


def test_poziom_porownujemy_z_progiem():
    assert docelowe.ocen(0.02, 0.01, 0.03, 20, "-", 15, prog=0.05, pomijalnosc=False)[0] == "potwierdzone"
    assert docelowe.ocen(0.06, 0.04, 0.08, 9, "-", 15, prog=0.05, pomijalnosc=False)[0] == "niejednoznaczne"


def test_ocen_przewidywania_dla_roznicy_i_poziomu():
    miary = pd.DataFrame(
        [("A", "k4_R2", z, 0.6) for z in range(1001, 1021)]
        + [("A", "k1_R2", z, 0.01 * (z % 3)) for z in range(1001, 1021)],
        columns=["seria", "wariant", "ziarno", "S_D"],
    )
    pary = wstepne.porownaj_pary(miary, {"A": (("A", "k4_R2", "A", "k1_R2"),)})
    przewidywania = (
        docelowe.Przewidywanie("A1", "S_D", "+", ("A", "k4_R2"), ("A", "k1_R2")),
        docelowe.Przewidywanie("A2", "S_D", "-", ("A", "k1_R2"), prog=0.05),
    )

    oceny = docelowe.ocen_przewidywania(miary, pary, przewidywania, 15)

    assert oceny["ocena"].tolist() == ["potwierdzone", "potwierdzone"]
    assert oceny["zgodne"].tolist() == [20, 20]
    assert oceny["zgodne_z_przewidywaniem"].all()


def test_przewidywania_liczbowe():
    podsumowanie = pd.DataFrame([
        {"seria": "B", "wariant": "p1_R2", "n_ziaren": 20, "n_bez_wymarcia": 20, "n_K_D_utrwalone": 4},
        {"seria": "C", "wariant": "a0.85_k1", "n_ziaren": 20, "n_bez_wymarcia": 20, "n_K_D_utrwalone": 0},
        {"seria": "C", "wariant": "a0.85_k4", "n_ziaren": 20, "n_bez_wymarcia": 19, "n_K_D_utrwalone": 0},
    ])

    wynik = docelowe.ocen_przewidywania_liczbowe(podsumowanie)

    assert wynik["ocena"].tolist() == ["niepotwierdzone", "potwierdzone", "niepotwierdzone"]


def test_m_pop_w_czasie_pomija_niezaliczone_i_pokolenia_bez_dylematow(tmp_path):
    for identyfikator, s in (("A_k1_R2_z1001", [3, 0, 1]), ("A_k1_R2_z1002", [9, 9, 9])):
        katalog = tmp_path / "A" / identyfikator
        katalog.mkdir(parents=True)
        pd.DataFrame({"pokolenie": [0, 1, 2], "S": s, "K": [1, 0, 3], "D": [4, 0, 4]}).to_csv(
            katalog / "pokolenia.csv", index=False
        )
    kontrole = pd.DataFrame([
        {"seria": "A", "wariant": "k1_R2", "ziarno": 1001, "id": "A_k1_R2_z1001", "ok": True},
        {"seria": "A", "wariant": "k1_R2", "ziarno": 1002, "id": "A_k1_R2_z1002", "ok": False},
    ])

    przebiegi = docelowe.m_pop_w_czasie(tmp_path, kontrole, ("A",))

    assert przebiegi["ziarno"].unique().tolist() == [1001]
    assert przebiegi["M_pop"].tolist()[::2] == [0.5, -0.5]
    assert np.isnan(przebiegi["M_pop"].iloc[1])


def test_porownania_i_przewidywania_wskazuja_warianty_z_planu():
    warianty = {
        (seria, wariant.nazwa)
        for seria in docelowe.SERIE
        for wariant in wczytaj_serie(docelowe.KATALOG_SERII / f"{seria}.toml").warianty
    }
    porownania = {p for zestaw in docelowe.POROWNANIA.values() for p in zestaw}

    assert {s: len(z) for s, z in docelowe.POROWNANIA.items()} == {"A": 16, "B": 13, "C": 4, "C_ruch": 2}
    assert all((s, w) in warianty and (sr, o) in warianty for s, w, sr, o in porownania)
    for p in docelowe.PRZEWIDYWANIA:
        assert p.wariant in warianty
        assert p.odniesienie is None or (*p.wariant, *p.odniesienie) in porownania
    assert all(wariant in warianty for _, wariant, *_ in docelowe.PRZEWIDYWANIA_LICZBOWE)
