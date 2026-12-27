"""Okno, pary ziaren, wymarcia, ocena przewidywań, CA-2 i klasy CA-3 w analizie serii docelowych (#100, #101)."""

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


def test_wariant_bez_zaliczonych_przebiegow_nie_blokuje_pozostalych():
    miary = pd.DataFrame(
        [("A", w, z, 0.0, s) for w, s in (("k4_R2", 0.6), ("k1_R2", 0.1)) for z in range(1001, 1021)],
        columns=["seria", "wariant", "ziarno", "wymarcie", "S_D"],
    )
    porownania = {"A": (("A", "k2_R2", "A", "k1_R2"), ("A", "k4_R2", "A", "k2_R2"),
                        ("A", "k4_R2", "A", "k1_R2"))}
    przewidywania = (
        docelowe.Przewidywanie("A1", "S_D", "+", ("A", "k2_R2"), ("A", "k1_R2")),
        docelowe.Przewidywanie("A1", "S_D", "+", ("A", "k4_R2"), ("A", "k1_R2")),
        docelowe.Przewidywanie("A2", "S_D", "-", ("A", "k2_R2"), prog=0.05),
    )

    pary = wstepne.porownaj_pary(miary, porownania)
    oceny = docelowe.ocen_przewidywania(miary, pary, przewidywania, 15)

    s_d = pary.loc[pary["miara"].eq("S_D")]
    assert s_d["pary"].tolist() == [0, 0, 20]
    assert s_d["kierunek_sredniej"].tolist() == ["brak danych", "brak danych", "wzrost"]
    assert oceny["ocena"].tolist() == ["brak danych", "potwierdzone", "brak danych"]
    assert oceny["n"].tolist() == [0, 20, 0]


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
    miary = ["n_K_D_utrwalone", "n_wymarlych", "n_kradnacy_zgodni"]
    liczby = pd.DataFrame([
        ("B", "p1_R2", 4, 0, 16), ("C", "a0.85_k1", 0, 0, 0),
        ("C", "a0.85_k4", 0, 1, 0), ("B", "p1_R63", 9, 0, 14),
    ], columns=["seria", "wariant", *miary]).set_index(["seria", "wariant"])

    wynik = docelowe.ocen_przewidywania_liczbowe(
        liczby.assign(**{f"{miara}_ocenione": 20 for miara in miary}), 20
    )

    assert wynik["ocena"].tolist() == [
        "niepotwierdzone", "potwierdzone", "niepotwierdzone", "potwierdzone", "niepotwierdzone",
    ]
    assert wynik["ocenione"].eq(20).all()


@pytest.mark.parametrize(
    "wartosc,ocenione,najmniej,najwiecej,oczekiwana",
    [
        (0, 20, 0, 0, "potwierdzone"),
        (0, 1, 0, 0, "nierozstrzygnięte"),  # uwaga z recenzji: jeden przebieg i zero wymarć
        (1, 1, 0, 0, "niepotwierdzone"),  # jedno wymarcie wystarcza niezależnie od braków
        (12, 19, 5, 13, "potwierdzone"),  # najwyżej 13
        (13, 19, 5, 13, "nierozstrzygnięte"),
        (3, 19, 5, 13, "niepotwierdzone"),  # najwyżej 4
        (4, 19, 5, 13, "nierozstrzygnięte"),
        (0, 0, 0, 0, "brak danych"),
    ],
)
def test_brakujace_ziarna_moga_zostawic_przewidywanie_nierozstrzygniete(
    wartosc, ocenione, najmniej, najwiecej, oczekiwana
):
    assert docelowe.ocen_liczbe(wartosc, ocenione, 20, najmniej, najwiecej) == oczekiwana


def _miary_kradziezy(*ziarna):
    return pd.DataFrame(
        [("B", "p1_R2", 1001 + i, *ziarno) for i, ziarno in enumerate(ziarna)],
        columns=["seria", "wariant", "ziarno", "wymarcie", "K_D", "udzial_kradnacych"],
    )


def test_liczby_ziaren_odrozniaja_wymarcie_od_braku_danych():
    miary = _miary_kradziezy(
        (0.0, 0.30, 0.10),  # utrwalona i klasa – zgodne
        (0.0, 0.05, 0.00),  # ani utrwalona, ani klasa – zgodne
        (0.0, 0.25, 0.01),  # utrwalona bez klasy – niezgodne
        (1.0, np.nan, np.nan),  # wymarcie – wynik, ale nie zgodność
        (0.0, np.nan, np.nan),  # bez dylematów – brak wyniku
        (0.0, 0.05, np.nan),  # nikt nie ma D ≥ 5 – K/D znane, klasy nie
    )

    liczby = docelowe.liczby_ziaren(miary).loc[("B", "p1_R2")]

    assert liczby.to_dict() == {
        "n_wymarlych": 1, "n_wymarlych_ocenione": 6,
        "n_K_D_utrwalone": 2, "n_K_D_utrwalone_ocenione": 5,
        "n_kradnacy_zgodni": 2, "n_kradnacy_zgodni_ocenione": 4,
    }


def test_ziarno_bez_danych_nie_podbija_zgodnosci_do_15():
    miary = _miary_kradziezy(*[(0.0, 0.3, 0.1)] * 14, *[(0.0, 0.3, 0.0)] * 5, (0.0, np.nan, np.nan))

    wynik = docelowe.ocen_przewidywania_liczbowe(docelowe.liczby_ziaren(miary), 20)

    zgodnosc = wynik.set_index(["wariant", "miara"]).loc[("B/p1_R2", "n_kradnacy_zgodni")]
    assert (zgodnosc["wartosc"], zgodnosc["ocenione"]) == (14, 19)
    assert zgodnosc["ocena"] == "nierozstrzygnięte"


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

    assert {s: len(z) for s, z in docelowe.POROWNANIA.items()} == {
        "A": 16, "B": 13, "C": 4, "C_ruch": 2, "D": 10,
    }
    assert all((s, w) in warianty and (sr, o) in warianty for s, w, sr, o in porownania)
    for p in docelowe.PRZEWIDYWANIA:
        assert p.wariant in warianty
        assert p.odniesienie is None or (*p.wariant, *p.odniesienie) in porownania
    assert all(wariant in warianty for _, wariant, *_ in docelowe.PRZEWIDYWANIA_LICZBOWE)


def _agent(pokolenie, s, k, d, zywy=True, rodzic=False):
    przyczyna = PRZYCZYNA_KONIEC_POKOLENIA if zywy else PRZYCZYNA_KONIEC_POKOLENIA - 1
    return {"pokolenie": pokolenie, "S": s, "K": k, "D": d,
            "przyczyna_smierci": przyczyna, "kwalifikacja": rodzic}


def test_miary_strategii_na_recznie_policzonym_przykladzie():
    agenci = pd.DataFrame([
        _agent(1, 10, 0, 10, rodzic=True),  # przed oknem – pomijamy
        _agent(2, 4, 0, 6, rodzic=True),  # M_wyg = 4/8 = 0,5; dzielący
        _agent(2, 0, 3, 6),  # M_wyg = −3/8; kradnący
        _agent(2, 1, 1, 6, zywy=False),  # M_wyg = 0; obojętny, zmarły
        _agent(2, 0, 0, 2),  # D < 5 – poza klasami
        _agent(3, 2, 0, 8, rodzic=True),  # M_wyg = 0,2; dzielący
        _agent(3, 1, 2, 8),  # M_wyg = −0,1; kradnący
    ])

    miary = docelowe.miary_strategii(_pokolenia(4), agenci, limit=4, okno=2)

    # Δ_kw: pokolenie 2: 0,5 − (−0,375); pokolenie 3: 0,2 − (−0,1).
    assert miary["delta_kw"] == pytest.approx((0.875 + 0.3) / 2)
    # Δ_przez: tylko pokolenie 2 ma zmarłych: (0,5 − 0,375) / 2 − 0.
    assert miary["delta_przez"] == pytest.approx(0.0625)
    assert miary["udzial_dzielacych"] == pytest.approx(2 / 5)
    assert miary["udzial_kradnacych"] == pytest.approx(2 / 5)
    assert miary["udzial_obojetnych"] == pytest.approx(1 / 5)
    assert miary["udzial_malo_dylematow"] == pytest.approx(1 / 6)


def test_granice_klas_S_rowne_K_i_D_ponizej_progu():
    agenci = pd.DataFrame([
        _agent(3, 1, 0, 5),  # S/D = 0,2 i S > K – dzielący
        _agent(3, 2, 2, 5),  # S = K – obojętny mimo S/D ≥ 0,2
        _agent(3, 0, 1, 5),  # K/D = 0,2 i K > S – kradnący
        _agent(3, 3, 0, 4),  # D = 4 < 5 – poza klasami
    ])

    miary = docelowe.miary_strategii(_pokolenia(4), agenci, limit=4, okno=1)

    assert [miary[f"udzial_{k}"] for k in ("dzielacych", "kradnacych", "obojetnych")] == pytest.approx([1 / 3] * 3)
    assert miary["udzial_malo_dylematow"] == pytest.approx(1 / 4)


def test_pusta_grupa_i_wymarcie_daja_brak_wartosci():
    bez_zmarlych_i_rodzicow = pd.DataFrame([_agent(3, 2, 0, 6), _agent(3, 0, 0, 2)])
    miary = docelowe.miary_strategii(_pokolenia(4), bez_zmarlych_i_rodzicow, limit=4, okno=1)
    assert np.isnan(miary["delta_kw"]) and np.isnan(miary["delta_przez"])
    assert miary["udzial_dzielacych"] == 1.0

    tylko_malo_dylematow = pd.DataFrame([_agent(3, 0, 0, 2)])
    miary = docelowe.miary_strategii(_pokolenia(4), tylko_malo_dylematow, limit=4, okno=1)
    assert np.isnan(miary["udzial_obojetnych"]) and miary["udzial_malo_dylematow"] == 1.0

    wymarle = _pokolenia(4)
    wymarle.loc[3, "zywi_koniec"] = 0
    miary = docelowe.miary_strategii(wymarle, tylko_malo_dylematow, limit=4, okno=1)
    assert all(np.isnan(wartosc) for wartosc in miary.values())
