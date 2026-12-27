"""Seria D: zasoby w pokoleniach 30–39, czas i pokolenie 0 dla różnych h (#77)."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from analiza import eksperymenty_docelowe as docelowe
from analiza import konfiguracje_sieci as sieci
from moralnosc.konfiguracja import wczytaj_konfiguracje
from moralnosc.petla import uruchom_przebieg
from moralnosc.pomiar import PRZYCZYNA_KONIEC_POKOLENIA
from moralnosc.seria import wczytaj_serie


@pytest.fixture(scope="module")
def definicja():
    return wczytaj_serie(docelowe.KATALOG_SERII / "D.toml")


def _zapisz_przebieg(katalog, identyfikator, zywi, zasoby):
    folder = katalog / "D" / identyfikator
    folder.mkdir(parents=True)
    pd.DataFrame({"pokolenie": range(len(zywi)), "zywi_koniec": zywi,
                  **dict.fromkeys(sieci.SONDA_P0, 0.1)}).to_csv(folder / "pokolenia.csv", index=False)
    pd.DataFrame(
        [(g, PRZYCZYNA_KONIEC_POKOLENIA, z) for g, z in enumerate(zasoby)]
        + [(g, PRZYCZYNA_KONIEC_POKOLENIA - 1, 999.0) for g in range(len(zywi))],  # zmarli się nie liczą
        columns=["pokolenie", "przyczyna_smierci", "zasoby_koniec"],
    ).to_csv(folder / "agenci.csv", index=False)


def test_zasoby_30_39_i_czas_na_policzone_pokolenie(tmp_path):
    _zapisz_przebieg(tmp_path, "zyje", [5] * 50, [1.0] * 30 + [60.0] * 5 + [80.0] * 5 + [500.0] * 10)
    _zapisz_przebieg(tmp_path, "wymarl", [5] * 39 + [0], [40.0] * 39)
    kontrole = pd.DataFrame(
        [("D", "h0", 1001, "zyje", 100.0, True), ("D", "h0", 1002, "wymarl", 40.0, True),
         ("D", "h0", 1003, "niezaliczony", 1.0, False), ("A", "k1_R2", 1001, "inna_seria", 1.0, True)],
        columns=["seria", "wariant", "ziarno", "id", "czas_s", "ok"])
    miary = pd.DataFrame([("D", "h0", 1001, 0.0), ("D", "h0", 1002, 1.0), ("A", "k1_R2", 1001, 0.0)],
                         columns=["seria", "wariant", "ziarno", "wymarcie"])

    wynik = sieci.miary_sieci(miary, sieci.wczytaj_pokolenia(tmp_path, kontrole), kontrole).set_index("ziarno")

    assert wynik.index.tolist() == [1001, 1002]
    assert wynik.loc[1001, "zasoby_30_39"] == 70.0
    assert np.isnan(wynik.loc[1002, "zasoby_30_39"])
    assert wynik["czas_pokolenia_s"].tolist() == [2.0, 1.0]


def test_pewnosc_zalezy_od_h_a_nie_od_k(definicja):
    pewnosc = sieci.pewnosc_pokolenia_0(replace(definicja, ziarna=(1, 2)))

    srednie = pewnosc.groupby("wariant")["pewnosc_p0"].mean()
    assert pewnosc["pewnosc_p0"].between(1 / 8, 1).all()
    assert [srednie[f"h{h}"] for h in sieci.WARTOSCI_H] == [srednie[f"h{h}_k8"] for h in sieci.WARTOSCI_H]
    assert srednie["h16"] > srednie["h0"]


def test_pewnosc_liczona_dla_tych_samych_genomow_co_w_przebiegu(definicja, monkeypatch):
    cfg = wczytaj_konfiguracje("konfiguracje/referencyjna_km4.toml")
    cfg["przebieg"] |= {"ziarno": 7, "pokolenia": 1, "kroki": 1}
    z_przebiegu = []
    uruchom_przebieg(cfg, po_pokoleniu=lambda stan, pomiar, *_: z_przebiegu.append(stan.genomy.copy()))
    uzyte = []
    monkeypatch.setattr(sieci, "sonda", lambda genomy, cfg: uzyte.append(genomy.copy()) or (np.ones((1, 1, 1)),) * 2)

    h8 = next(w for w in definicja.warianty if w.nazwa == "h8")
    sieci.pewnosc_pokolenia_0(replace(definicja, ziarna=(7,), warianty=(h8,)))

    assert np.array_equal(uzyte[0], z_przebiegu[0])


def test_kazda_konfiguracja_sieci_ma_odniesienie_z_planu(definicja):
    pary = {(wariant, odniesienie) for _, wariant, _, odniesienie in sieci.POROWNANIA}
    assert pary == {
        ("h0", "h8"), ("h4", "h8"), ("h16", "h8"),
        ("h0_k8", "h8_k8"), ("h4_k8", "h8_k8"), ("h16_k8", "h8_k8"),
        ("h0_k8", "h0"), ("h4_k8", "h4"), ("h8_k8", "h8"), ("h16_k8", "h16"),
    }
    ocenione = [p for p in docelowe.PRZEWIDYWANIA if p.id == "D"]
    assert len(ocenione) == 7 and not any("k8" in p.wariant[1] for p in ocenione)


def test_wykres_powstaje_mimo_wariantu_bez_zaliczonych_przebiegow(tmp_path):
    pokolenia = pd.DataFrame([
        {"wariant": f"h{h}{dopisek}", "ziarno": 1001, "pokolenie": p, "zywi_koniec": 10, "zasoby_zywych": 5.0}
        for h in (0, 8, 16) for dopisek in ("", "_k8") for p in range(3)
    ])

    sieci.wykres_w_czasie(pokolenia, 3, tmp_path / "D.pdf")

    assert (tmp_path / "D.pdf").stat().st_size > 0
