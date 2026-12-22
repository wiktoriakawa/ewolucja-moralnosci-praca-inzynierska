"""Testy przetwarzania danych formularza bez otwierania okna."""

from itertools import islice

from PIL import Image
import pytest

from moralnosc.gui import (
    KONFIGURACJA_BAZOWA,
    WYSOKOSC_PODGLADU,
    _klatki_podgladu,
    _pokolenia_gif,
    _wartosc,
    _zapisz_toml,
)
from moralnosc.konfiguracja import BladKonfiguracji, wczytaj_konfiguracje


def test_wartosc_przyjmuje_liczby_i_zglasza_bledny_format():
    assert _wartosc("przebieg.pokolenia", " 30 ", 500) == 30
    assert _wartosc("koszty.p", "0,5", 1.0) == 0.5
    assert _wartosc("ewolucja.r", "auto", 0.025) == "auto"
    with pytest.raises(BladKonfiguracji, match=r"przebieg\.pokolenia"):
        _wartosc("przebieg.pokolenia", "abc", 500)


def test_pokolenia_gif_sprawdza_format_i_zakres():
    assert _pokolenia_gif("29, 0 29", 30) == [0, 29]
    for tekst in ("", "-1", "30"):
        with pytest.raises(ValueError, match="0–29"):
            _pokolenia_gif(tekst, 30)
    with pytest.raises(ValueError, match="oddzielone"):
        _pokolenia_gif("abc", 30)


def test_zapisz_toml_zachowuje_konfiguracje(tmp_path):
    cfg = wczytaj_konfiguracje(KONFIGURACJA_BAZOWA)
    cfg["ewolucja"]["r"] = "auto"
    cfg["zapis"].update(dylematy=False, katalog="wyniki/próba GUI/dane")
    plik = tmp_path / "przebieg.toml"

    _zapisz_toml(cfg, plik)

    assert wczytaj_konfiguracje(plik) == cfg


def test_podglad_pokazuje_wszystkie_klatki_w_kolko(tmp_path):
    """Przy dwóch klatkach (np. wymarcie po pierwszym kroku) widać też ostatnią."""
    plik = tmp_path / "dwie.gif"
    czerwona, niebieska = (Image.new("RGB", (400, 640), kolor) for kolor in ("red", "blue"))
    czerwona.save(plik, save_all=True, append_images=[niebieska], duration=70, loop=0)

    with Image.open(plik) as gif:
        klatki = list(islice(_klatki_podgladu(gif), 4))

    assert [obraz.getpixel((5, 5)) for obraz, _ in klatki] == [(255, 0, 0), (0, 0, 255)] * 2
    assert {obraz.size for obraz, _ in klatki} == {(200, WYSOKOSC_PODGLADU)}
    assert {czas for _, czas in klatki} == {70}
