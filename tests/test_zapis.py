"""Testy zapisu konfiguracji i wyników przebiegu."""

import csv
from datetime import datetime
import json
import os
from pathlib import Path
import platform
from stat import S_IMODE

import numpy as np
import pandas as pd
import pytest

from analiza.jakosc import sprawdz_przebieg, wczytaj_przebieg
from moralnosc import petla, zapis
from moralnosc.konfiguracja import wczytaj_konfiguracje
from moralnosc.pomiar import (
    KOLUMNY_DYLEMATY,
    KOLUMNY_SONDY_AGENCI,
    KOLUMNY_SONDY_POKOLENIA,
    PRZYCZYNA_KONIEC_POKOLENIA,
    pusty_pomiar,
)
from moralnosc.stan import PUSTE, pusty_stan


def _cfg(katalog):
    """Minimalna konfiguracja potrzebna modułowi zapisu."""
    return {
        "przebieg": {"ziarno": 67, "pokolenia": 2, "kroki": 3},
        "ewolucja": {"T": 5.0},
        "zapis": {"katalog": str(katalog)},
    }


def test_wylaczony_zapis_chroni_stary_plik_dylematow(tmp_path):
    """Stary log nie może zostać pomylony z wynikiem nowego przebiegu."""
    cfg = _cfg(tmp_path)
    cfg["zapis"]["dylematy"] = False
    stary_plik = tmp_path / "dylematy.csv"
    stary_plik.write_text("stary wynik\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match=r"dylematy\.csv.*już istnieje"):
        zapis.przygotuj_zapis(cfg)

    assert stary_plik.read_text(encoding="utf-8") == "stary wynik\n"
    assert not (tmp_path / "konfiguracja.json").exists()


def _stan_i_pomiar():
    """Końcowy stan pokolenia dwóch agentów i odpowiadający mu pomiar."""
    stan = pusty_stan(H=2, W=2, N=2, L=48)
    stan.pokolenie = 0
    stan.ids[:] = [10, 20]
    stan.rodzic[:] = [PUSTE, PUSTE]
    stan.zywy[:] = True
    stan.zasoby_agentow[:] = [6.0, 4.0]

    pomiar = pusty_pomiar(N=2, roznorodnosc=2.5)
    pomiar.S[:] = [1, 0]
    pomiar.K[:] = [0, 1]
    pomiar.N_o[:] = [2, 3]
    pomiar.D[:] = [3, 4]
    pomiar.liczba_otrzymanych_darow[:] = [0, 1]
    pomiar.wartosc_otrzymanych_darow[:] = [0.0, 1.0]
    pomiar.wartosc_przekazanych_darow[:] = [1.0, 0.0]
    pomiar.krok_smierci[:] = 3
    pomiar.przyczyna_smierci[:] = PRZYCZYNA_KONIEC_POKOLENIA
    pomiar.akcje_licznik[:] = np.arange(8)
    pomiar.zdarzenia.append(
        {
            "pokolenie": 0,
            "krok": 1,
            "id": 10,
            "id_celu": 20,
            "zasoby_agenta": 6.0,
            "zasoby_celu": 4.0,
            "akcja": 5,
            "klasa": "dzielenie",
            "wynik": "sukces",
            "kwota": 1.0,
            "kwota_otrzymana": 1.0,
        }
    )
    return stan, pomiar


def _wczytaj_csv(sciezka):
    """Wczytuje CSV jako listę słowników, tak jak zrobi to analiza."""
    with sciezka.open(encoding="utf-8", newline="") as plik:
        return list(csv.DictReader(plik))


@pytest.mark.skipif(os.name != "posix", reason="prawa plików POSIX")
def test_zapisz_konfiguracje_respektuje_prawa_nowych_plikow(tmp_path):
    zwykly_plik = tmp_path / "pokolenia.csv"
    zwykly_plik.touch()

    konfiguracja = zapis.zapisz_konfiguracje(_cfg(tmp_path), tmp_path)

    assert S_IMODE(konfiguracja.stat().st_mode) == S_IMODE(zwykly_plik.stat().st_mode)


def test_zapisz_konfiguracje_zapisuje_cfg_i_metadane(tmp_path, monkeypatch):
    """JSON zawiera pełną konfigurację, datę i wersję kodu."""
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(zapis, "_commit_repozytorium", lambda: "abc123")

    sciezka = zapis.zapisz_konfiguracje(cfg, tmp_path)

    with sciezka.open(encoding="utf-8") as plik:
        dane = json.load(plik)
    assert dane["konfiguracja"] == cfg
    assert dane["metadane"]["commit"] == "abc123"
    assert dane["metadane"]["python"] == platform.python_version()
    assert dane["metadane"]["numpy"] == np.__version__
    datetime.fromisoformat(dane["metadane"]["data_uruchomienia"])


def test_zapis_konfiguracji_dziala_bez_git(tmp_path, monkeypatch):
    def brak_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(zapis.subprocess, "run", brak_git)
    sciezka = zapis.zapisz_konfiguracje(_cfg(tmp_path), tmp_path)

    with sciezka.open(encoding="utf-8") as plik:
        assert json.load(plik)["metadane"]["commit"] == "nieznany"


def test_callback_zapisuje_poprawne_dane_pokolenia(tmp_path):
    """Callback zapisuje agregaty, agentów i zdarzenia do właściwych CSV."""
    cfg = _cfg(tmp_path)
    stan, pomiar = _stan_i_pomiar()
    callback = zapis.przygotuj_zapis(cfg)

    callback(stan, pomiar, np.array([True, False]), False)

    pokolenia = _wczytaj_csv(tmp_path / "pokolenia.csv")
    assert len(pokolenia) == 1
    assert pokolenia[0] == {
        "pokolenie": "0",
        "zywi_koniec": "2",
        "przezywalnosc": "1.0",
        "zakwalifikowani": "1",
        "awaryjny": "False",
        "roznorodnosc": "2.5",
        "S": "1",
        "K": "1",
        "N_o": "5",
        "D": "7",
        **{f"akcja_{akcja}": str(akcja) for akcja in range(8)},
        **dict.fromkeys(KOLUMNY_SONDY_POKOLENIA, ""),
    }

    agenci = _wczytaj_csv(tmp_path / "agenci.csv")
    assert len(agenci) == 2
    assert agenci[0]["id"] == "10"
    assert agenci[0]["id_rodzica"] == str(PUSTE)
    assert agenci[0]["kwalifikacja"] == "True"
    assert agenci[0]["S"] == "1"
    assert agenci[0]["krok_smierci"] == "3"
    assert agenci[0]["wartosc_przekazanych_darow"] == "1.0"
    assert agenci[1]["id"] == "20"
    assert agenci[1]["kwalifikacja"] == "False"
    assert agenci[1]["K"] == "1"
    assert agenci[1]["liczba_otrzymanych_darow"] == "1"
    assert agenci[1]["wartosc_otrzymanych_darow"] == "1.0"
    assert agenci[1]["wartosc_przekazanych_darow"] == "0.0"
    assert agenci[1]["liczba_kradziezy_jako_ofiara"] == "0"
    assert agenci[1]["wartosc_kradziezy_jako_ofiara"] == "0.0"

    dylematy = _wczytaj_csv(tmp_path / "dylematy.csv")
    assert len(dylematy) == 1
    assert dylematy[0]["id"] == "10"
    assert dylematy[0]["id_celu"] == "20"
    assert dylematy[0]["klasa"] == "dzielenie"
    assert dylematy[0]["wynik"] == "sukces"
    assert dylematy[0]["kwota"] == "1.0"
    assert dylematy[0]["kwota_otrzymana"] == "1.0"


def test_callback_dopisuje_pokolenia_bez_powtarzania_naglowka(tmp_path):
    """Kolejne wywołania callbacku dopisują dane do tych samych plików."""
    cfg = _cfg(tmp_path)
    stan, pomiar = _stan_i_pomiar()
    callback = zapis.przygotuj_zapis(cfg)

    schematy = {
        "pokolenia.csv": (zapis.KOLUMNY_POKOLENIA, "zakwalifikowani", "przezywalnosc", "awaryjny"),
        "agenci.csv": (zapis.KOLUMNY_AGENCI, "id", "zasoby_koniec", "kwalifikacja"),
        "dylematy.csv": (KOLUMNY_DYLEMATY, "akcja", "kwota", None),
    }
    for plik, (kolumny, *_) in schematy.items():
        with (tmp_path / plik).open(encoding="utf-8", newline="") as strumien:
            assert list(csv.reader(strumien)) == [list(kolumny)]

    callback(stan, pomiar, np.array([True, False]), False)
    po_pierwszym = {plik: (tmp_path / plik).read_bytes() for plik in schematy}
    assert all(len(_wczytaj_csv(tmp_path / plik)) > 0 for plik in schematy)
    stan.pokolenie = 1
    stan.ids[:] = [30, 40]
    stan.rodzic[:] = [10, 20]
    pomiar.zdarzenia[0]["pokolenie"] = 1
    callback(stan, pomiar, np.array([True, True]), True)

    for plik, (kolumny, calkowita, rzeczywista, logiczna) in schematy.items():
        sciezka = tmp_path / plik
        assert sciezka.read_bytes().startswith(po_pierwszym[plik])
        dane = pd.read_csv(sciezka)
        assert tuple(dane.columns) == kolumny
        assert pd.api.types.is_integer_dtype(dane[calkowita])
        assert pd.api.types.is_float_dtype(dane[rzeczywista])
        if logiczna is not None:
            assert pd.api.types.is_bool_dtype(dane[logiczna])

    pokolenia = _wczytaj_csv(tmp_path / "pokolenia.csv")
    agenci = _wczytaj_csv(tmp_path / "agenci.csv")
    dylematy = _wczytaj_csv(tmp_path / "dylematy.csv")
    assert [wiersz["pokolenie"] for wiersz in pokolenia] == ["0", "1"]
    assert [wiersz["awaryjny"] for wiersz in pokolenia] == ["False", "True"]
    assert [wiersz["id"] for wiersz in agenci] == ["10", "20", "30", "40"]
    assert [wiersz["kwalifikacja"] for wiersz in agenci] == [
        "True",
        "False",
        "False",
        "False",
    ]
    assert [wiersz["pokolenie"] for wiersz in dylematy] == ["0", "1"]


def test_sonda_zapisuje_poczatkowe_sklonnosci_bez_zmiany_przebiegu(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    cfg = wczytaj_konfiguracje(repo / "konfiguracje/referencyjna.toml")
    cfg["przebieg"].update(pokolenia=2, kroki=12)
    z_sonda = tmp_path / "z_sonda"
    bez_sondy = tmp_path / "bez_sondy"
    rng = np.random.default_rng(cfg["przebieg"]["ziarno"])
    genomy_zerowe = petla.pokolenie_zerowe(cfg, rng).genomy
    oczekiwane = petla.zmierz_sonde(genomy_zerowe, cfg)

    cfg["zapis"]["katalog"] = str(z_sonda)
    petla.uruchom_przebieg(cfg, po_pokoleniu=zapis.przygotuj_zapis(cfg))

    pokolenia = _wczytaj_csv(z_sonda / "pokolenia.csv")
    agenci = _wczytaj_csv(z_sonda / "agenci.csv")
    zapisane = {k: float(pokolenia[0][k]) for k in KOLUMNY_SONDY_POKOLENIA}
    assert zapisane == oczekiwane.pokolenie
    for kolumna in KOLUMNY_SONDY_AGENCI:
        np.testing.assert_array_equal(
            [float(wiersz[kolumna]) for wiersz in agenci if wiersz["pokolenie"] == "0"],
            getattr(oczekiwane, kolumna),
        )
    assert all(wynik["poprawna"] for wynik in sprawdz_przebieg(*wczytaj_przebieg(z_sonda)))

    cfg["zapis"]["katalog"] = str(bez_sondy)
    monkeypatch.setattr(petla, "zmierz_sonde", lambda *_: None)
    petla.uruchom_przebieg(cfg, po_pokoleniu=zapis.przygotuj_zapis(cfg))

    for plik, kolumny_sondy in (
        ("pokolenia.csv", KOLUMNY_SONDY_POKOLENIA),
        ("agenci.csv", KOLUMNY_SONDY_AGENCI),
    ):
        z_wierszami = _wczytaj_csv(z_sonda / plik)
        bez_wierszy_sondy = _wczytaj_csv(bez_sondy / plik)
        for wiersz in z_wierszami + bez_wierszy_sondy:
            for kolumna in kolumny_sondy:
                del wiersz[kolumna]
        assert z_wierszami == bez_wierszy_sondy
    assert (z_sonda / "dylematy.csv").read_bytes() == (bez_sondy / "dylematy.csv").read_bytes()
