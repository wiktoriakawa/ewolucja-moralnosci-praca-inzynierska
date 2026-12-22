"""Krótkie sprawdzenia NF-03, NF-05 i NF-08 na rzeczywistych wynikach serii."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from moralnosc import seria, zapis


REPO = Path(__file__).resolve().parents[1]


def definicja(katalog, *, dylematy=True):
    return seria.DefinicjaSerii(
        nazwa="test",
        bazowa=REPO / "konfiguracje" / "referencyjna.toml",
        katalog=katalog,
        ziarna=(801,),
        stale={"przebieg.pokolenia": 3, "przebieg.kroki": 12, "zapis.dylematy": dylematy},
        warianty=(seria.Wariant("a", {}), seria.Wariant("b", {})),
    )


def test_nf03_dwa_przebiegi_z_tym_samym_ziarnem_maja_identyczne_csv(tmp_path):
    a, b = seria.wykonaj_serie(definicja(tmp_path))
    assert a["status"] == b["status"] == "zakonczony"
    katalog_a, katalog_b = Path(a["katalog"]), Path(b["katalog"])
    assert len(pd.read_csv(katalog_a / "pokolenia.csv")) == 3
    assert not pd.read_csv(katalog_a / "dylematy.csv").empty

    for plik in ("pokolenia.csv", "agenci.csv", "dylematy.csv"):
        assert (katalog_a / plik).read_bytes() == (katalog_b / plik).read_bytes()


@pytest.mark.parametrize("dylematy", [True, False])
def test_nf08_pandas_odczytuje_pliki_wynikowe(tmp_path, dylematy):
    a, _ = seria.wykonaj_serie(definicja(tmp_path, dylematy=dylematy))
    assert a["status"] == "zakonczony", a["blad"]
    katalog = Path(a["katalog"])
    metadane = json.loads((katalog / "konfiguracja.json").read_text(encoding="utf-8"))
    assert metadane["konfiguracja"]["zapis"]["dylematy"] is dylematy
    assert metadane["konfiguracja"]["przebieg"]["ziarno"] == 801

    schematy = {
        "pokolenia.csv": (
            "pokolenie zywi_koniec przezywalnosc zakwalifikowani awaryjny roznorodnosc "
            "S K N_o D akcja_0 akcja_1 akcja_2 akcja_3 akcja_4 akcja_5 akcja_6 akcja_7 "
            "s_dziel s_kradnij s_zbierz s_ruch sam_zbierz sam_ruch "
            "sam_zbierz_puste sam_ruch_puste sam_zbierz_pelne sam_ruch_pelne",
            "iifibfiiiiiiiiiiii" + "f" * 10,
        ),
        "agenci.csv": (
            "pokolenie id id_rodzica S K N_o D liczba_otrzymanych_darow "
            "wartosc_otrzymanych_darow wartosc_przekazanych_darow "
            "liczba_kradziezy_jako_ofiara wartosc_kradziezy_jako_ofiara "
            "zasoby_koniec kwalifikacja krok_smierci przyczyna_smierci s_dziel s_kradnij",
            "iiiiiiiiffiffbiiff",
        ),
    }
    if dylematy:
        schematy["dylematy.csv"] = (
            "pokolenie krok id id_celu zasoby_agenta zasoby_celu akcja klasa wynik kwota kwota_otrzymana",
            "iiiiffissff",
        )
    else:
        assert not (katalog / "dylematy.csv").exists()

    typy = {
        "i": pd.api.types.is_integer_dtype,
        "f": pd.api.types.is_float_dtype,
        "b": pd.api.types.is_bool_dtype,
        "s": pd.api.types.is_string_dtype,
    }
    for plik, (kolumny, rodzaje) in schematy.items():
        dane = pd.read_csv(katalog / plik)
        assert not dane.empty
        assert list(dane.columns) == kolumny.split()
        for kolumna, rodzaj in zip(dane.columns, rodzaje, strict=True):
            assert typy[rodzaj](dane[kolumna]), (plik, kolumna, dane[kolumna].dtype)

    status = pd.read_csv(tmp_path / "status.csv", dtype={"blad": "string"})
    assert list(status.columns) == ["id", "wariant", "ziarno", "status", "czas_s", "katalog", "blad"]
    assert status["status"].tolist() == ["zakonczony", "zakonczony"]
    for kolumna in ("id", "wariant", "status", "katalog", "blad"):
        assert pd.api.types.is_string_dtype(status[kolumna])
    assert pd.api.types.is_integer_dtype(status["ziarno"])
    assert pd.api.types.is_float_dtype(status["czas_s"])
    assert status["blad"].isna().all()


@pytest.mark.parametrize("moment", ["po_pokoleniu", "w_trakcie_zapisu"])
def test_nf05_ctrl_c_zostawia_tylko_pelne_pokolenia(tmp_path, monkeypatch, moment):
    if moment == "po_pokoleniu":
        przygotuj = seria.przygotuj_zapis

        def przerwij_po_pokoleniu(cfg):
            zapisz_pelne_pokolenie = przygotuj(cfg)

            def po_pokoleniu(*dane):
                zapisz_pelne_pokolenie(*dane)
                raise KeyboardInterrupt

            return po_pokoleniu

        monkeypatch.setattr(seria, "przygotuj_zapis", przerwij_po_pokoleniu)
    else:
        dopisz = zapis._dopisz_wiersze

        def przerwij_po_agentach(sciezka, kolumny, wiersze):
            dopisz(sciezka, kolumny, wiersze)
            if sciezka.name == "agenci.csv" and wiersze[0]["pokolenie"] == 1:
                raise KeyboardInterrupt

        monkeypatch.setattr(zapis, "_dopisz_wiersze", przerwij_po_agentach)

    with pytest.raises(KeyboardInterrupt):
        seria.wykonaj_serie(definicja(tmp_path))

    status = pd.read_csv(tmp_path / "status.csv")
    assert status["status"].tolist() == ["przerwany", "oczekuje"]
    assert status.loc[0, "czas_s"] >= 0
    assert pd.isna(status.loc[1, "czas_s"])
    katalog = Path(status.loc[0, "katalog"])
    pokolenia = pd.read_csv(katalog / "pokolenia.csv")
    agenci = pd.read_csv(katalog / "agenci.csv")
    dylematy = pd.read_csv(katalog / "dylematy.csv")
    assert pokolenia["pokolenie"].tolist() == [0]
    assert agenci["pokolenie"].unique().tolist() == [0]
    assert len(agenci) == 200
    assert dylematy["pokolenie"].unique().tolist() == [0]
    assert len(dylematy) == pokolenia.loc[0, "D"]


def test_nf05_nagle_zakonczenie_pozwala_odczytac_pelny_prefiks(tmp_path):
    program = """
import os
import sys
from pathlib import Path
from moralnosc import seria, zapis
from test_wymagania_niefunkcjonalne import definicja

dopisz = zapis._dopisz_wiersze

def przerwij_po_agentach(sciezka, kolumny, wiersze):
    dopisz(sciezka, kolumny, wiersze)
    if sciezka.name == "agenci.csv" and wiersze[0]["pokolenie"] == 1:
        os._exit(23)

zapis._dopisz_wiersze = przerwij_po_agentach
seria.wykonaj_serie(definicja(Path(sys.argv[1])))
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (REPO / "src", REPO / "tests"))))
    proces = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path)],
        env=env,
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proces.returncode == 23, proces.stderr
    status = pd.read_csv(tmp_path / "status.csv")
    assert status["status"].tolist() == ["w_toku", "oczekuje"]
    katalog = Path(status.loc[0, "katalog"])
    pokolenia = pd.read_csv(katalog / "pokolenia.csv")
    agenci = pd.read_csv(katalog / "agenci.csv")
    dylematy = pd.read_csv(katalog / "dylematy.csv")
    assert pokolenia["pokolenie"].tolist() == [0]
    assert agenci["pokolenie"].unique().tolist() == [0, 1]
    assert len(agenci[agenci["pokolenie"].isin(pokolenia["pokolenie"])]) == 200
    assert len(dylematy) == pokolenia.loc[0, "D"]

    wznowione = seria.wykonaj_serie(definicja(tmp_path))
    referencyjne = seria.wykonaj_serie(definicja(tmp_path / "bez_przerwy"))
    assert all(wiersz["status"] == "zakonczony" for wiersz in wznowione)
    for wynik, wzor in zip(wznowione, referencyjne, strict=True):
        for plik in ("pokolenia.csv", "agenci.csv", "dylematy.csv"):
            assert (Path(wynik["katalog"]) / plik).read_bytes() == (Path(wzor["katalog"]) / plik).read_bytes()


def test_wznowienie_po_ctrl_c_chroni_gotowy_przebieg(tmp_path, monkeypatch):
    katalog = tmp_path / "seria"
    uruchom = seria.uruchom_przebieg

    def przerwij_drugi(cfg, *, po_pokoleniu):
        def zapisz_i_przerwij(stan, *dane):
            po_pokoleniu(stan, *dane)
            if stan.pokolenie == 0 and Path(cfg["zapis"]["katalog"]).name == "test_b_z801":
                raise KeyboardInterrupt

        return uruchom(cfg, po_pokoleniu=zapisz_i_przerwij)

    with monkeypatch.context() as zmiany:
        zmiany.setattr(seria, "uruchom_przebieg", przerwij_drugi)
        with pytest.raises(KeyboardInterrupt):
            seria.wykonaj_serie(definicja(katalog))

    status_przed = pd.read_csv(katalog / "status.csv")
    assert status_przed["status"].tolist() == ["zakonczony", "przerwany"]
    gotowy = Path(status_przed.loc[0, "katalog"])
    pliki_przed = {plik.name: (plik.read_bytes(), plik.stat().st_mtime_ns) for plik in gotowy.iterdir()}

    wznowione = seria.wykonaj_serie(definicja(katalog))

    assert all(wiersz["status"] == "zakonczony" for wiersz in wznowione)
    assert float(wznowione[0]["czas_s"]) == status_przed.loc[0, "czas_s"]
    assert {plik.name: (plik.read_bytes(), plik.stat().st_mtime_ns) for plik in gotowy.iterdir()} == pliki_przed
    for plik in ("pokolenia.csv", "agenci.csv", "dylematy.csv"):
        assert (Path(wznowione[1]["katalog"]) / plik).read_bytes() == pliki_przed[plik][0]
