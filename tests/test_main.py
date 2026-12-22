"""Test interfejsu uruchamiania przebiegu z pliku konfiguracyjnego."""

import csv
import json
import os
import subprocess
import sys

from PIL import Image
import pytest

from moralnosc import __main__ as cli
from moralnosc.animacja import KOLOR_AGENTA
from moralnosc.konfiguracja import BladKonfiguracji


main = cli.main


def _utworz_toml(konfiguracja, katalog_wynikow, *, pokolenia=2, koszt_zycia=0.1, dylematy=True):
    konfiguracja.write_text(
        f"""
[przebieg]
ziarno = 67
pokolenia = {pokolenia}
kroki = 2

[plansza]
H = 2
W = 2

[populacja]
N = 2

[zasoby]
c_min = 1.0
c_max = 2.0
alfa = 1.0

[obserwacje]
skala = 2.0

[koszty]
m = {koszt_zycia}
ruch = 0.0
s = 1.0
c_k = 0.5
p = 1.0
x = 1.0

[siec]
tryb = "argmax"
tau = 1.0
h = 0

[ewolucja]
T = 0.0
E0 = 100.0
r = 0.0
sigma = 0.0
w_max = 4.0
R = 1

[zapis]
katalog = "{katalog_wynikow.as_posix()}"
dylematy = {str(dylematy).lower()}
""".strip(),
        encoding="utf-8",
    )


def test_main_uruchamia_przebieg_i_zapisuje_wyniki(tmp_path):
    """Polecenie przebieg tworzy JSON i trzy pliki CSV."""
    katalog_wynikow = tmp_path / "wyniki"
    konfiguracja = tmp_path / "test.toml"
    _utworz_toml(konfiguracja, katalog_wynikow)

    kod_wyjscia = main(["przebieg", str(konfiguracja)])

    assert kod_wyjscia == 0
    assert {sciezka.name for sciezka in katalog_wynikow.iterdir()} == {
        "konfiguracja.json",
        "pokolenia.csv",
        "agenci.csv",
        "dylematy.csv",
    }
    with (katalog_wynikow / "konfiguracja.json").open(encoding="utf-8") as plik:
        zapisana_konfiguracja = json.load(plik)["konfiguracja"]
    assert zapisana_konfiguracja["przebieg"]["ziarno"] == 67
    assert zapisana_konfiguracja["przebieg"]["pokolenia"] == 2


def test_przebieg_z_przekierowanym_wyjsciem_i_kodowaniem_cp1252(tmp_path):
    konfiguracja = tmp_path / "test.toml"
    katalog_wynikow = tmp_path / "wyniki"
    _utworz_toml(konfiguracja, katalog_wynikow)

    log = tmp_path / "przebieg.log"
    with log.open("wb") as wyjscie:
        wynik = subprocess.run(
            [sys.executable, "-m", "moralnosc", "przebieg", str(konfiguracja)],
            env={**os.environ, "PYTHONIOENCODING": "cp1252"},
            stdout=wyjscie,
            stderr=subprocess.PIPE,
            check=False,
        )

    assert wynik.returncode == 0, wynik.stderr.decode("utf-8", errors="replace")
    assert "Zakończono pokolenie 1" in log.read_text(encoding="utf-8")
    with (katalog_wynikow / "pokolenia.csv").open(encoding="utf-8", newline="") as plik:
        assert [wiersz["pokolenie"] for wiersz in csv.DictReader(plik)] == ["0", "1"]


def test_animacja_zapisuje_wybrane_pokolenia_bez_zmian_w_csv(tmp_path):
    zwykly = tmp_path / "zwykly"
    nagrany = tmp_path / "nagrany"
    konfiguracja = tmp_path / "test.toml"
    _utworz_toml(konfiguracja, zwykly, pokolenia=3)
    assert main(["przebieg", str(konfiguracja)]) == 0
    _utworz_toml(konfiguracja, nagrany, pokolenia=3)
    assert main(["przebieg", str(konfiguracja), "--animuj-pokolenia", "0", "2", "--fps", "10"]) == 0

    animacje = nagrany / "animacje"
    assert {plik.name for plik in animacje.iterdir()} == {"pokolenie_000.gif", "pokolenie_002.gif"}
    for plik in animacje.iterdir():
        with Image.open(plik) as gif:
            assert gif.n_frames == 3  # Stan początkowy oraz dwa pełne kroki.
            assert gif.info["duration"] == 100
    for nazwa in ("pokolenia.csv", "agenci.csv", "dylematy.csv"):
        assert (nagrany / nazwa).read_bytes() == (zwykly / nazwa).read_bytes()


def test_animacja_zapisuje_ostatni_krok_przy_wymarciu(tmp_path, capsys):
    katalog = tmp_path / "wyniki"
    konfiguracja = tmp_path / "test.toml"
    _utworz_toml(konfiguracja, katalog, koszt_zycia=1000.0)

    opcje = ["--animuj-pokolenia", "0", "1"]
    assert main(["przebieg", str(konfiguracja), *opcje]) == 0

    animacje = katalog / "animacje"
    assert {plik.name for plik in animacje.iterdir()} == {"pokolenie_000.gif"}
    assert "pominięto animacje pokoleń [1]" in capsys.readouterr().out
    with Image.open(animacje / "pokolenie_000.gif") as gif:
        assert gif.n_frames == 2  # Klatka początkowa i krok, w którym zginęli wszyscy.
        kolor_agenta = KOLOR_AGENTA
        assert kolor_agenta in {kolor for _, kolor in gif.convert("RGB").crop((0, 62, gif.width, 510)).getcolors()}
        gif.seek(1)
        assert kolor_agenta not in {kolor for _, kolor in gif.convert("RGB").crop((0, 62, gif.width, 510)).getcolors()}


@pytest.mark.parametrize("opcje", [
    ["--animuj-pokolenia", "2"],
    ["--animuj-pokolenia", "-1"],
    ["--animuj-pokolenia", "0", "--fps", "0"],
    ["--fps", "20"],
])
def test_bledne_ustawienia_animacji_nie_tworza_wynikow(tmp_path, opcje):
    katalog = tmp_path / "wyniki"
    konfiguracja = tmp_path / "test.toml"
    _utworz_toml(konfiguracja, katalog)

    assert main(["przebieg", str(konfiguracja), *opcje]) == 2
    assert not katalog.exists()


def test_przebieg_bez_nadpisz_zachowuje_wszystkie_wyniki(tmp_path, capsys):
    katalog = tmp_path / "wyniki"
    konfiguracja = tmp_path / "test.toml"
    _utworz_toml(konfiguracja, katalog)
    polecenie = ["przebieg", str(konfiguracja), "--animuj-pokolenia", "0"]
    assert main(polecenie) == 0
    przed = {plik: (plik.read_bytes(), plik.stat().st_mtime_ns) for plik in katalog.rglob("*") if plik.is_file()}

    assert main(polecenie[:2]) == 2
    po = {plik: (plik.read_bytes(), plik.stat().st_mtime_ns) for plik in katalog.rglob("*") if plik.is_file()}
    assert po == przed
    assert "--nadpisz" in capsys.readouterr().err


def test_przebieg_z_nadpisz_zastepuje_wyniki_i_zachowuje_obce_pliki(tmp_path, capsys):
    katalog = tmp_path / "wyniki"
    konfiguracja = tmp_path / "test.toml"
    _utworz_toml(konfiguracja, katalog)
    polecenie = ["przebieg", str(konfiguracja)]
    assert main([*polecenie, "--animuj-pokolenia", "0"]) == 0
    notatki = katalog / "animacje" / "notatki.txt"
    notatki.write_text("zachowaj", encoding="utf-8")
    _utworz_toml(konfiguracja, katalog, pokolenia=1, dylematy=False)

    assert main([*polecenie, "--nadpisz"]) == 0

    assert not (katalog / "dylematy.csv").exists()
    assert not (katalog / "animacje" / "pokolenie_000.gif").exists()
    assert notatki.read_text(encoding="utf-8") == "zachowaj"
    assert len((katalog / "pokolenia.csv").read_text(encoding="utf-8").splitlines()) == 2
    assert "Zakończono pokolenie 0" in capsys.readouterr().out


def test_przebieg_nie_nadpisuje_katalogu_zajetego_przez_drugi_przebieg(tmp_path, capsys):
    katalog = tmp_path / "wyniki"
    konfiguracja = tmp_path / "test.toml"
    _utworz_toml(konfiguracja, katalog)

    with cli.zablokuj_katalog_wynikow(katalog):
        assert main(["przebieg", str(konfiguracja), "--nadpisz"]) == 2

    assert not katalog.exists()
    assert "zajęty przez inny przebieg" in capsys.readouterr().err


def test_przerwany_przebieg_ma_krotki_komunikat_i_zwalnia_katalog(tmp_path, monkeypatch, capsys):
    katalog = tmp_path / "wyniki"
    konfiguracja = tmp_path / "test.toml"
    _utworz_toml(konfiguracja, katalog)
    polecenie = ["przebieg", str(konfiguracja)]

    def przerwij(*_args, **_kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as zmiany:
        zmiany.setattr(cli, "uruchom_przebieg", przerwij)
        assert main(polecenie) == 130

    assert capsys.readouterr().err == "Przerwano przebieg (Ctrl+C).\n"
    assert main([*polecenie, "--nadpisz"]) == 0


def test_main_seria_raportuje_postep_i_przerwanie(monkeypatch, capsys):
    monkeypatch.setattr(cli, "wczytaj_serie", lambda _sciezka: object())

    def przerwij(_definicja, *, raportuj_postep):
        raportuj_postep(2, 3, "test_b_z801")
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "wykonaj_serie", przerwij)

    assert main(["seria", "test.toml"]) == 130
    wynik = capsys.readouterr()
    assert wynik.out == "Przebieg 2/3: test_b_z801\n"
    assert "Uruchom to samo polecenie" in wynik.err
    assert "Traceback" not in wynik.err


def test_main_czytelnie_konczy_program_dla_blednej_konfiguracji(
    tmp_path, monkeypatch, capsys
):
    """Błąd konfiguracji daje kod 2 i jedną wiadomość zamiast tracebacka."""
    def zglos_blad(_sciezka):
        raise BladKonfiguracji("siec.h: wartość musi być >= 0")

    monkeypatch.setattr(cli, "wczytaj_konfiguracje", zglos_blad)

    kod_wyjscia = main(["przebieg", str(tmp_path / "bledna.toml")])

    wynik = capsys.readouterr()
    assert kod_wyjscia == 2
    assert wynik.out == ""
    assert "siec.h" in wynik.err
    assert "Traceback" not in wynik.err


def test_main_uruchamia_serie_i_zwraca_blad_gdy_jeden_przebieg_sie_nie_udaje(
    tmp_path, monkeypatch, capsys
):
    """Polecenie seria raportuje wszystkie statusy i zwraca kod 1 po błędzie przebiegu."""
    definicja_toml = tmp_path / "seria.toml"
    definicja_toml.write_text(
        """
[seria]
nazwa = "test"
bazowa = "bazowa.toml"
katalog = "wyniki"
ziarna = [1]

[[warianty]]
nazwa = "wariant"
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        cli,
        "wykonaj_serie",
        lambda _definicja, **_opcje: [
            {
                "id": "test_wariant_z1",
                "status": "blad",
                "blad": "RuntimeError: awaria",
            }
        ],
    )

    kod_wyjscia = main(["seria", str(definicja_toml)])

    wynik = capsys.readouterr()
    assert kod_wyjscia == 1
    assert "test_wariant_z1: blad" in wynik.out
    assert "RuntimeError: awaria" in wynik.out
