"""Testy podsumowania przebiegu dla GUI, bez otwierania okna."""

import csv
import json

import pandas as pd
import pytest

from analiza.eksperymenty_wstepne import miary_przebiegu
from moralnosc.__main__ import main
from moralnosc.gui import KONFIGURACJA_BAZOWA, _zapisz_toml
from moralnosc.konfiguracja import wczytaj_konfiguracje
from moralnosc.podsumowanie import kopiuj_wyniki, podsumuj_przebieg
from moralnosc.zapis import KOLUMNY_POKOLENIA


def _zapisz_przebieg(katalog, pokolenia, *, plan=50, N=200):
    """Zapisuje pokolenia.csv (pozostałe kolumny równe 0) i konfiguracja.json."""
    katalog.mkdir(parents=True, exist_ok=True)
    with (katalog / "pokolenia.csv").open("w", encoding="utf-8", newline="") as plik:
        zapis = csv.DictWriter(plik, fieldnames=KOLUMNY_POKOLENIA)
        zapis.writeheader()
        for wiersz in pokolenia:
            zapis.writerow({**dict.fromkeys(KOLUMNY_POKOLENIA, 0), **wiersz})
    cfg = {"konfiguracja": {"przebieg": {"pokolenia": plan}, "populacja": {"N": N}}}
    (katalog / "konfiguracja.json").write_text(json.dumps(cfg), encoding="utf-8")
    return katalog


def test_podsumowanie_liczy_ostatnie_dziesiec_pokolen(tmp_path):
    # Pokolenia zapisane od końca: funkcja sama je sortuje. Okno to pokolenia 2–11.
    pokolenia = [
        {"pokolenie": i, "zywi_koniec": 100 + i, "S": 100 * i, "K": 100, "D": 1000} for i in reversed(range(12))
    ]
    wynik = podsumuj_przebieg(_zapisz_przebieg(tmp_path, pokolenia))

    assert (wynik.pokolenie_od, wynik.pokolenie_do) == (2, 11)
    assert wynik.zywi == pytest.approx(106.5)
    assert wynik.D == 10_000
    assert (wynik.S_D, wynik.K_D, wynik.M_pop) == pytest.approx((0.65, 0.10, 0.55))
    assert wynik.wymarcie is None
    assert [wartosc for _, wartosc, _ in wynik.wiersze()] == ["106,5", "65,0 %", "10,0 %", "0,55"]
    assert wynik.wiersze()[0][2].startswith("Średnio w pokoleniach 2–11;")
    assert "z 10\u00a0000 dylematów" in wynik.wiersze()[1][2]
    assert "wybrał dzielenie" in wynik.wiersze()[1][2]
    assert wynik.opis_wymarcia() == "Populacja przetrwała wszystkie 50 pokoleń."


def test_podsumowanie_po_wymarciu_podaje_pokolenie(tmp_path):
    pokolenia = [
        {"pokolenie": 0, "zywi_koniec": 40, "S": 0, "K": 4, "D": 10},
        {"pokolenie": 1, "zywi_koniec": 5, "S": 1, "K": 2, "D": 10},
        {"pokolenie": 2, "zywi_koniec": 0, "S": 0, "K": 0, "D": 0},
    ]
    wynik = podsumuj_przebieg(_zapisz_przebieg(tmp_path, pokolenia, plan=30))

    assert (wynik.pokolenie_od, wynik.pokolenie_do, wynik.wymarcie) == (0, 2, 2)
    assert wynik.zywi == pytest.approx(15)
    assert wynik.M_pop == pytest.approx(-0.25)
    assert wynik.wiersze()[3][1] == "−0,25"
    assert wynik.opis_wymarcia() == "Populacja wymarła w pokoleniu 2 (z planowanych 30)."


def test_podsumowanie_bez_dylematow(tmp_path):
    pokolenia = [{"pokolenie": 0, "zywi_koniec": 50, "S": 0, "K": 0, "D": 0}]
    wynik = podsumuj_przebieg(_zapisz_przebieg(tmp_path, pokolenia))
    assert wynik.wiersze()[0][2].startswith("W pokoleniu 0;")

    assert (wynik.S_D, wynik.K_D, wynik.M_pop) == (None, None, None)
    assert [wartosc for _, wartosc, _ in wynik.wiersze()][1:] == ["brak dylematów"] * 3


def test_podsumowanie_pustego_pliku_zglasza_blad(tmp_path):
    with pytest.raises(ValueError, match="żadnego pokolenia"):
        podsumuj_przebieg(_zapisz_przebieg(tmp_path, []))


def test_podsumowanie_prawdziwego_przebiegu_zgadza_sie_z_analiza(tmp_path):
    """Liczby z GUI są takie same jak miary okna w analizie serii (eksperymenty_wstepne)."""
    cfg = wczytaj_konfiguracje(KONFIGURACJA_BAZOWA)
    cfg["przebieg"].update(pokolenia=12, kroki=60)
    cfg["zapis"].update(dylematy=False, katalog=str(tmp_path / "dane"))
    _zapisz_toml(cfg, tmp_path / "przebieg.toml")
    assert main(["przebieg", str(tmp_path / "przebieg.toml")]) == 0

    wynik = podsumuj_przebieg(tmp_path / "dane")
    pokolenia = pd.read_csv(tmp_path / "dane" / "pokolenia.csv")
    agenci = pd.read_csv(tmp_path / "dane" / "agenci.csv")
    oczekiwane = miary_przebiegu(pokolenia, agenci, limit_pokolen=12)

    assert wynik.wymarcie is None
    assert (wynik.pokolenie_od, wynik.pokolenie_do) == (2, 11)
    assert wynik.zywi == pytest.approx(oczekiwane["zywi_srednia"])
    assert wynik.D == oczekiwane["D"] > 0
    assert (wynik.S_D, wynik.K_D, wynik.M_pop) == pytest.approx(
        (oczekiwane["S_D"], oczekiwane["K_D"], oczekiwane["M_pop"])
    )


@pytest.fixture
def dane(tmp_path):
    katalog = tmp_path / "dane"
    katalog.mkdir()
    for nazwa in ("pokolenia.csv", "agenci.csv", "konfiguracja.json"):
        (katalog / nazwa).write_text(f"nowy {nazwa}", encoding="utf-8")
    return katalog


def test_kopiuj_wyniki_kopiuje_trzy_pliki_i_dylematy_gdy_sa(tmp_path, dane):
    cel = tmp_path / "cel"
    cel.mkdir()
    zapisane = kopiuj_wyniki(dane, cel)
    assert sorted(plik.name for plik in zapisane) == ["agenci.csv", "konfiguracja.json", "pokolenia.csv"]
    assert (cel / "agenci.csv").read_text(encoding="utf-8") == "nowy agenci.csv"

    (dane / "dylematy.csv").write_text("dylematy", encoding="utf-8")
    drugi = tmp_path / "drugi"
    drugi.mkdir()
    assert "dylematy.csv" in {plik.name for plik in kopiuj_wyniki(dane, drugi)}


def test_kopiuj_wyniki_nie_nadpisuje_bez_zgody(tmp_path, dane):
    cel = tmp_path / "cel"
    cel.mkdir()
    (cel / "agenci.csv").write_text("stary", encoding="utf-8")

    with pytest.raises(FileExistsError, match="agenci.csv"):
        kopiuj_wyniki(dane, cel)
    assert sorted(plik.name for plik in cel.iterdir()) == ["agenci.csv"]
    assert (cel / "agenci.csv").read_text(encoding="utf-8") == "stary"

    kopiuj_wyniki(dane, cel, nadpisz=True)
    assert (cel / "agenci.csv").read_text(encoding="utf-8") == "nowy agenci.csv"


@pytest.mark.parametrize("nadpisz", [False, True])
def test_kopiuj_wyniki_nie_miesza_plikow_z_dwoch_przebiegow(tmp_path, dane, nadpisz):
    """Stary dylematy.csv zostałby obok plików przebiegu, który go nie zapisał."""
    cel = tmp_path / "cel"
    cel.mkdir()
    (cel / "dylematy.csv").write_text("stary", encoding="utf-8")

    with pytest.raises(ValueError, match="dylematy.csv z innego przebiegu"):
        kopiuj_wyniki(dane, cel, nadpisz=nadpisz)
    assert [plik.name for plik in cel.iterdir()] == ["dylematy.csv"]


def test_kopiuj_wyniki_zglasza_brak_pliku(tmp_path, dane):
    (dane / "agenci.csv").unlink()
    cel = tmp_path / "cel"
    cel.mkdir()
    with pytest.raises(FileNotFoundError, match="agenci.csv"):
        kopiuj_wyniki(dane, cel)
    assert not any(cel.iterdir())
