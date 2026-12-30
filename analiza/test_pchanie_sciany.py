"""Zliczanie ruchów w ścianę i na zajęte pole (#77, decyzja 12)."""

import numpy as np
import pandas as pd
import pytest

from analiza import pchanie_sciany as sciana
from moralnosc.konfiguracja import wczytaj_konfiguracje
from moralnosc.petla import uruchom_przebieg
from moralnosc.stan import RUCH_E, RUCH_N, RUCH_W, ZBIERZ, pusty_stan
from moralnosc.zapis import przygotuj_zapis


def test_rozroznia_sciane_zajete_pole_i_udany_ruch():
    stan = pusty_stan(H=3, W=3, N=5, L=1)
    stan.pozycje[:] = [[0, 0], [1, 1], [1, 2], [2, 0], [2, 2]]
    stan.zywy[:] = [True, True, True, True, False]
    stan.pokolenie = 4
    licznik = sciana.LicznikRuchow(od_pokolenia=4)
    licznik(stan, None, None)

    # 0: w ścianę; 1: na zajęte pole agenta 2; 2: udany ruch w górę; 3: zbiera; 4: martwy
    stan.pozycje[2] = [0, 2]
    licznik(stan, np.array([RUCH_W, RUCH_E, RUCH_N, ZBIERZ, RUCH_E]), None)

    assert (licznik.akcje, licznik.ruchy, licznik.sciana, licznik.zajete) == (4, 3, 1, 1)


def test_pomija_pokolenia_przed_oknem():
    stan = pusty_stan(H=2, W=2, N=1, L=1)
    stan.zywy[:] = True
    licznik = sciana.LicznikRuchow(od_pokolenia=5)
    licznik(stan, None, None)
    licznik(stan, np.array([RUCH_N]), None)
    assert licznik.akcje == 0


@pytest.fixture
def przebieg(tmp_path):
    cfg = wczytaj_konfiguracje("konfiguracje/referencyjna_km4.toml")
    cfg["przebieg"] |= {"ziarno": 3, "pokolenia": 3, "kroki": 40}
    cfg["zapis"] |= {"katalog": str(tmp_path / "p"), "dylematy": False}
    uruchom_przebieg(cfg, po_pokoleniu=przygotuj_zapis(cfg))
    return tmp_path / "p"


def test_powtorzony_przebieg_daje_udzialy_zgodne_z_zapisem(przebieg):
    wynik = sciana.policz_przebieg(przebieg, okno=2)

    zapisane = pd.read_csv(przebieg / "pokolenia.csv").iloc[1:]
    akcje = zapisane[[f"akcja_{i}" for i in range(8)]].sum()
    assert wynik["udzial_ruchu"] == pytest.approx(akcje.iloc[:4].sum() / akcje.sum())
    assert 0 < wynik["sciana_w_ruchach"] < wynik["zablokowane_w_ruchach"] < 1


def test_niezgodny_zapis_zglasza_blad(przebieg):
    plik = przebieg / "pokolenia.csv"
    dane = pd.read_csv(plik)
    dane.loc[2, "akcja_0"] += 1
    dane.to_csv(plik, index=False)

    with pytest.raises(ValueError, match="różni się od zapisanego"):
        sciana.policz_przebieg(przebieg, okno=2)
