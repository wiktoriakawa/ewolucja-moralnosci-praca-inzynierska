"""Stabilność CA-2 i CA-3 względem a i D_min (#77)."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from analiza import eksperymenty_docelowe as docelowe
from analiza import eksperymenty_wstepne as wstepne
from analiza import stabilnosc
from moralnosc.pomiar import PRZYCZYNA_KONIEC_POKOLENIA


@pytest.fixture(autouse=True)
def _mniej_losowan(monkeypatch):
    monkeypatch.setattr(wstepne, "LICZBA_PROB_BOOTSTRAP", 500)


def _kombinacje(delta, udzialy=None, seria="A", wariant="k1_R2", ziarna=4):
    """Jeden wariant: delta[(a, D_min)] w każdym ziarnie z małym rozrzutem, udzialy[D_min] bez rozrzutu."""
    udzialy = udzialy or dict.fromkeys(stabilnosc.WARTOSCI_D_MIN, 0.0)
    wiersze = []
    for i in range(ziarna):
        wiersz = {"seria": seria, "wariant": wariant, "ziarno": 1001 + i}
        for a, d_min in product(stabilnosc.WARTOSCI_A, stabilnosc.WARTOSCI_D_MIN):
            wiersz[f"delta_kw__D{d_min}__a{a}"] = delta[(a, d_min)] + 0.001 * i
        for klasa, d_min in product(stabilnosc.KLASY, stabilnosc.WARTOSCI_D_MIN):
            wiersz[f"{klasa}__D{d_min}"] = udzialy[d_min]
        wiersze.append(wiersz)
    return pd.DataFrame(wiersze)


def _stale(wartosc):
    return {k: wartosc for k in product(stabilnosc.WARTOSCI_A, stabilnosc.WARTOSCI_D_MIN)}


def test_kombinacje_na_recznie_policzonym_przykladzie():
    pokolenia = pd.DataFrame({"pokolenie": [0, 1], "zywi_koniec": [3, 3]})
    agenci = pd.DataFrame(
        [(0, 9, 0, 10, True), (1, 4, 0, 10, True), (1, 0, 0, 10, False), (1, 0, 3, 4, False)],
        columns=["pokolenie", "S", "K", "D", "kwalifikacja"],
    ).assign(przyczyna_smierci=PRZYCZYNA_KONIEC_POKOLENIA)

    miary = stabilnosc.miary_kombinacji(docelowe.miary_strategii, pokolenia, agenci, limit=2, okno=1)

    # D_min = 3: rodzic 4/(10 + a), pozostali średnio (0 − 3/(4 + a)) / 2; D_min ≥ 5: agent z D = 4 odpada.
    assert miary["delta_kw__D3__a1"] == pytest.approx(4 / 11 + 3 / 5 / 2)
    assert miary["delta_kw__D5__a2"] == pytest.approx(4 / 12)
    assert miary["delta_kw__D10__a5"] == pytest.approx(4 / 15)
    assert miary["udzial_kradnacych__D3"] == pytest.approx(1 / 3)
    assert miary["udzial_kradnacych__D5"] == 0.0
    assert len(miary) == 9 + 2 * 3


def test_rozdzielone_miary_glowne_nie_maja_kolumn_kombinacji():
    dane = _kombinacje(_stale(0.1)).assign(S_D=0.3)

    glowne, kombinacje = stabilnosc.rozdziel(dane)

    assert list(glowne) == ["seria", "wariant", "ziarno", "S_D"]
    assert "S_D" not in kombinacje and len(kombinacje.columns) == 3 + 9 + 2 * 3


@pytest.mark.parametrize("srednia,dol,gora,oczekiwany", [
    (0.1, 0.05, 0.2, "dodatnia, PU nie obejmuje 0"),
    (0.1, 0.0, 0.2, "dodatnia, PU obejmuje 0"),
    (-0.1, -0.2, 0.1, "ujemna, PU obejmuje 0"),
    (np.nan, np.nan, np.nan, "brak danych"),
])
def test_wniosek_ca2(srednia, dol, gora, oczekiwany):
    assert stabilnosc.wniosek_ca2(srednia, dol, gora) == oczekiwany


@pytest.mark.parametrize("odwrocone,zgodne,zalezy_od", [
    ((), 9, "–"),
    (((1, 10), (2, 10), (5, 10)), 6, "D_min"),
    (((5, 3), (5, 5), (5, 10)), 6, "a"),
    (((5, 10),), 8, "a i D_min"),
])
def test_ca2_stabilne_tylko_przy_9_zgodnych_kombinacjach(odwrocone, zgodne, zalezy_od):
    delta = _stale(0.1) | {klucz: -0.1 for klucz in odwrocone}

    _, oceny = stabilnosc.stabilnosc_ca2(_kombinacje(delta))

    ocena = oceny.iloc[0]
    assert (ocena["zgodne_kombinacje"], ocena["zalezy_od"]) == (zgodne, zalezy_od)
    assert ocena["stabilny"] == (zgodne == 9)


def test_glowna_kombinacja_daje_ten_sam_przedzial_co_ca2():
    dane = _kombinacje(_stale(0.02))
    miary = dane[["seria", "wariant", "ziarno"]].assign(delta_kw=dane["delta_kw__D5__a2"])

    ca2, _ = stabilnosc.stabilnosc_ca2(dane)

    glowny = ca2.loc[ca2["a"].eq(2) & ca2["D_min"].eq(5)].iloc[0]
    _, dol, gora = docelowe.poziom_miary(miary, "A", "k1_R2", "delta_kw")
    assert (glowny["pu95_dol"], glowny["pu95_gora"]) == (dol, gora)


def test_zamiana_kolejnosci_jest_istotna_powyzej_progu():
    udzialy = pd.DataFrame(
        {3: [0.40, 0.41, 0.50], 5: [0.42, 0.40, 0.44], 10: [0.42, 0.40, 0.44]}, index=["x", "y", "z"]
    )
    assert stabilnosc.zamiany_kolejnosci(udzialy)[["D_min", "wariant_1", "wariant_2", "istotna"]].values.tolist() == [
        [3, "x", "y", False]
    ]
    udzialy.loc["y", 3] = 0.46  # przy D_min = 5: x − y = +0,02, przy D_min = 3: −0,06
    assert stabilnosc.zamiany_kolejnosci(udzialy)["istotna"].tolist() == [True]


def test_ca3_liczy_pary_i_zamiany_na_serie():
    dane = pd.concat([
        _kombinacje(_stale(0.0), {3: 0.1, 5: 0.5, 10: 0.5}, seria, wariant="x") for seria in stabilnosc.SERIE
    ] + [
        _kombinacje(_stale(0.0), {3: 0.3, 5: 0.3, 10: 0.3}, seria, wariant="y") for seria in stabilnosc.SERIE
    ])

    udzialy, zamiany, oceny = stabilnosc.stabilnosc_ca3(dane)

    assert len(udzialy) == 3 * 2 * 2
    assert zamiany["D_min"].unique().tolist() == [3]
    assert oceny["pary"].eq(1).all() and oceny["istotne_zamiany"].eq(1).all()
    assert not oceny["stabilna"].any()
