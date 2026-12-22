"""Testy odbioru konfiguracji referencyjnej."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from analiza import weryfikacja
from moralnosc import seria


def _zapisz_przebieg(katalog: Path) -> None:
    """Tworzy minimalne dane pokoleń potrzebne podsumowaniu K5."""
    katalog.mkdir(parents=True)
    pd.DataFrame(
        {
            "pokolenie": [0, 1],
            "zywi_koniec": [2, 2],
            "przezywalnosc": [1.0, 1.0],
            "roznorodnosc": [1.0, 1.1],
        }
    ).to_csv(katalog / "pokolenia.csv", index=False)
    for nazwa in ("agenci.csv", "dylematy.csv"):
        (katalog / nazwa).write_text("kolumna\n", encoding="utf-8")


@pytest.mark.parametrize("usterka", [None, "czas", "RAM", "brak_RAM", "dane", "NF-03", "jakosc"])
def test_wykonaj_weryfikacje_zapisuje_raport_i_ocenia_limity(tmp_path, monkeypatch, usterka):
    """Raport ma nazwę serii i powstaje także przy niespełnionym warunku."""
    katalog_a = tmp_path / "odbior_a_z801"
    katalog_b = tmp_path / "odbior_b_z801"
    katalog_analizy = tmp_path / "analiza"
    _zapisz_przebieg(katalog_a)
    _zapisz_przebieg(katalog_b)
    statusy = [
        {
            "id": "odbior_a_z801",
            "wariant": "a",
            "ziarno": 801,
            "status": "zakonczony",
            "czas_s": weryfikacja.LIMIT_CZASU_S + int(usterka == "czas"),
            "katalog": str(katalog_a),
            "blad": "",
        },
        {
            "id": "odbior_b_z801",
            "wariant": "b",
            "ziarno": 801,
            "status": "zakonczony",
            "czas_s": 12.7,
            "katalog": str(katalog_b),
            "blad": "",
        },
    ]
    monkeypatch.setattr(
        weryfikacja,
        "wczytaj_serie",
        lambda _sciezka: SimpleNamespace(nazwa="odbior"),
    )
    monkeypatch.setattr(weryfikacja, "wykonaj_serie", lambda _definicja, *, wznawiaj: statusy)

    def kontrola(katalog, *_args, **_kwargs):
        return katalog != katalog_b or usterka != "jakosc"

    monkeypatch.setattr(weryfikacja, "analizuj", kontrola)
    monkeypatch.setattr(
        weryfikacja,
        "porownaj_przebiegi",
        lambda *_args: [{"poprawna": usterka != "NF-03"}],
    )
    zajety_ram = weryfikacja.LIMIT_RAM_B + int(usterka == "RAM")
    if usterka == "brak_RAM":
        zajety_ram = None
    monkeypatch.setattr(weryfikacja, "_szczytowa_pamiec_procesu_b", lambda: zajety_ram)
    if usterka == "dane":
        monkeypatch.setattr(weryfikacja, "LIMIT_DANYCH_B", 1)
    monkeypatch.setattr(weryfikacja, "_srodowisko", lambda: {"python": "test"})

    poprawna = weryfikacja.wykonaj_weryfikacje("odbior.toml", katalog_analizy)

    assert poprawna is (usterka is None)
    assert {
        "odbior_podsumowanie.csv",
        "odbior_podsumowanie.tex",
        "odbior_przebieg.pdf",
        "odbior_weryfikacja.json",
    }.issubset(plik.name for plik in katalog_analizy.iterdir())
    podsumowanie = pd.read_csv(katalog_analizy / "odbior_podsumowanie.csv")
    assert podsumowanie["czas_s"].tolist() == [status["czas_s"] for status in statusy]
    metadane = json.loads(
        (katalog_analizy / "odbior_weryfikacja.json").read_text(encoding="utf-8")
    )
    assert metadane["seria"] == "odbior"
    assert metadane["powtarzalnosc_NF-03"] is (usterka != "NF-03")
    assert metadane["kontrola_jakosci"] is (usterka != "jakosc")
    assert metadane["limity"] == {
        "NF-06_czas": usterka != "czas",
        "NF-07_RAM": usterka not in {"RAM", "brak_RAM"},
        "NF-07_dane": usterka != "dane",
    }


def test_wykonaj_weryfikacje_odrzuca_niepelna_serie(tmp_path, monkeypatch):
    """Brak drugiego nowego przebiegu uniemożliwia sprawdzenie NF-03."""
    monkeypatch.setattr(
        weryfikacja,
        "wczytaj_serie",
        lambda _sciezka: SimpleNamespace(nazwa="K5"),
    )
    monkeypatch.setattr(
        weryfikacja,
        "wykonaj_serie",
        lambda _definicja, *, wznawiaj: [
            {
                "id": "K5_a_z801",
                "status": "pominiety",
            }
        ],
    )

    try:
        weryfikacja.wykonaj_weryfikacje("K5.toml", tmp_path / "analiza")
    except weryfikacja.BladWeryfikacji as blad:
        assert "dokładnie dwóch" in str(blad)
    else:
        raise AssertionError("oczekiwano BladWeryfikacji")


@pytest.mark.parametrize(("poprawna", "kod"), [(True, 0), (False, 1)])
def test_main_zwraca_kod_zalezny_od_wyniku_weryfikacji(
    tmp_path, monkeypatch, capsys, poprawna, kod
):
    monkeypatch.setattr(weryfikacja, "_wykonaj_weryfikacje", lambda *_: poprawna)

    assert weryfikacja.main(["--wyjscie", str(tmp_path)]) == kod
    assert ("OK" if poprawna else "BLEDY") in capsys.readouterr().out


@pytest.mark.parametrize(
    "argumenty,nazwa,baza",
    [
        ([], "odbior", "referencyjna_km4.toml"),
        (["konfiguracje/kalibracja/K5.toml"], "K5", "referencyjna.toml"),
    ],
)
def test_main_wybiera_konfiguracje_i_katalog_raportu(argumenty, nazwa, baza, monkeypatch, capsys):
    def sprawdz_definicje(definicja, katalog):
        assert definicja.nazwa == nazwa
        assert definicja.bazowa.name == baza
        assert katalog == Path("wyniki/analiza") / nazwa
        plany = seria.rozwin_serie(definicja)
        assert [(plan.wariant.nazwa, plan.ziarno) for plan in plany] == [("a", 801), ("b", 801)]
        bazowa = seria.wczytaj_baze(definicja.bazowa)
        for plan in plany:
            cfg = seria.zbuduj_konfiguracje(definicja, plan, bazowa)
            assert cfg["przebieg"]["pokolenia"] == 500
            assert cfg["zapis"]["dylematy"] is True
        return True

    monkeypatch.setattr(weryfikacja, "_wykonaj_weryfikacje", sprawdz_definicje)

    assert weryfikacja.main(argumenty) == 0
    assert f"Weryfikacja {nazwa}: OK" in capsys.readouterr().out


def test_main_zglasza_brak_definicji_serii(tmp_path, capsys):
    assert weryfikacja.main([str(tmp_path / "brak.toml")]) == 2

    assert "brak.toml" in capsys.readouterr().err


@pytest.mark.skipif(sys.platform not in {"win32", "linux", "darwin"}, reason="pomiar zależy od systemu")
def test_srodowisko_odczytuje_pamiec_w_bajtach():
    calkowita = weryfikacja._srodowisko()["ram_b"]
    szczytowa = weryfikacja._szczytowa_pamiec_procesu_b()

    assert isinstance(calkowita, int) and calkowita > 1024**2
    assert isinstance(szczytowa, int) and szczytowa > 1024**2
