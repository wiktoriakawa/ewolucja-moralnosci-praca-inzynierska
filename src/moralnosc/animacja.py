"""Nagrywanie pozycji żywych agentów i eksport GIF-ów po pokoleniu."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from moralnosc.stan import Stan


# Obraz paletowy jest lżejszy od RGB przy składaniu setek klatek GIF-a.
TLO, SIATKA, AGENT, OBRYS_AGENTA, TEKST, POMOCNICZY = range(6)
PIERWSZY_ZASOB = 6
KOLOR_AGENTA = (238, 56, 110)
VIRIDIS = (
    (68, 1, 84),
    (72, 26, 108),
    (71, 47, 125),
    (65, 68, 135),
    (57, 86, 140),
    (49, 104, 142),
    (42, 120, 142),
    (35, 136, 142),
    (31, 152, 139),
    (34, 168, 132),
    (53, 183, 121),
    (84, 197, 104),
    (122, 209, 81),
    (165, 219, 54),
    (210, 226, 27),
    (253, 231, 37),
)
PALETA = [
    248, 250, 252,  # tło
    31, 41, 55,     # siatka
    *KOLOR_AGENTA,  # agenci
    54, 18, 34,     # obrys agentów
    25, 41, 59,     # tekst
    71, 91, 112,    # tekst pomocniczy
    *(skladowa for kolor in VIRIDIS for skladowa in kolor),
]


@dataclass(slots=True, frozen=True)
class Klatka:
    krok: int
    pozycje: NDArray[np.int64]
    zasoby_pol: NDArray[np.float64]


class NagraniePokolen:
    """Zachowuje klatki jednego pokolenia i zapisuje je do osobnego GIF-a."""

    def __init__(
        self,
        katalog: Path,
        pokolenia: set[int],
        *,
        c_max: float,
        fps: int = 20,
    ):
        if not 1 <= fps <= 100:
            raise ValueError("Tempo GIF-a musi mieć od 1 do 100 klatek na sekundę.")
        self.katalog = katalog
        self.pokolenia = frozenset(pokolenia)
        self.c_max = c_max
        # W pliku GIF czas klatki ma dokładność do setnych sekundy.
        self.czas_klatki_ms = round(100 / fps) * 10
        self._klatki: list[Klatka] = []

    def zapamietaj_klatke(self, stan: Stan) -> None:
        """Zapisuje pozycje i zasoby pól w wybranych pokoleniach."""
        if stan.pokolenie in self.pokolenia:
            # Kolejny krok zmienia obie tablice w Stanie, dlatego klatka musi
            # przechowywać ich kopie zamiast widoków na bieżący stan.
            pozycje = stan.pozycje[stan.zywy].copy()
            zasoby_pol = stan.zasoby_pol.copy()
            self._klatki.append(Klatka(stan.krok, pozycje, zasoby_pol))

    def zapisz_gif(self, stan: Stan) -> Path | None:
        """Zapisuje klatki zakończonego pokolenia i zwalnia ich pamięć."""
        if stan.pokolenie not in self.pokolenia or not self._klatki:
            return None

        self.katalog.mkdir(parents=True, exist_ok=True)
        sciezka = self.katalog / f"pokolenie_{stan.pokolenie:03d}.gif"
        tlo, x0, y0, skala = _narysuj_plansze(
            *stan.zajetosc.shape,
            c_max=self.c_max,
        )
        font_naglowka = ImageFont.load_default(size=21)
        font_podpisu = ImageFont.load_default(size=15)

        def narysuj(klatka: Klatka) -> Image.Image:
            obraz = tlo.copy()
            rysuj = ImageDraw.Draw(obraz)
            _narysuj_zasoby(
                rysuj,
                klatka.zasoby_pol,
                x0=x0,
                y0=y0,
                skala=skala,
                c_max=self.c_max,
            )
            _narysuj_siatke(
                rysuj,
                *stan.zajetosc.shape,
                x0=x0,
                y0=y0,
                skala=skala,
            )
            rysuj.text((20, 13), f"Pokolenie {stan.pokolenie}", fill=TEKST, font=font_naglowka)
            # Numer kroku odróżnia także klatki o tych samych pozycjach.
            rysuj.text(
                (21, 41),
                f"Krok {klatka.krok} / {stan.krok}   |   Agenci: {len(klatka.pozycje)}",
                fill=POMOCNICZY,
                font=font_podpisu,
            )
            promien = max(1, 0.37 * skala)
            grubosc_obrysu = max(1, round(0.12 * skala))
            for wiersz, kolumna in klatka.pozycje:
                x = x0 + (kolumna + 0.5) * skala
                y = y0 + (wiersz + 0.5) * skala
                rysuj.ellipse(
                    (x - promien, y - promien, x + promien, y + promien),
                    fill=AGENT,
                    outline=OBRYS_AGENTA,
                    width=grubosc_obrysu,
                )
            return obraz

        with NamedTemporaryFile(dir=self.katalog, suffix=".tmp", delete=False) as plik:
            tymczasowa = Path(plik.name)
        try:
            narysuj(self._klatki[0]).save(
                tymczasowa,
                format="GIF",
                save_all=True,
                append_images=(narysuj(klatka) for klatka in self._klatki[1:]),
                duration=self.czas_klatki_ms,
                loop=0,
            )
            tymczasowa.replace(sciezka)
        finally:
            tymczasowa.unlink(missing_ok=True)
        self._klatki.clear()
        return sciezka


def _narysuj_plansze(
    H: int,
    W: int,
    *,
    c_max: float,
) -> tuple[Image.Image, float, float, float]:
    """Tworzy stałe tło, legendę i skalę wspólną dla obu osi planszy."""
    obszar_planszy = 448
    margines = 20
    obraz = Image.new("P", (obszar_planszy + 2 * margines, obszar_planszy + 122), TLO)
    obraz.putpalette(PALETA)
    skala = obszar_planszy / max(H, W)
    x0 = margines + (obszar_planszy - W * skala) / 2
    y0 = 62 + (obszar_planszy - H * skala) / 2
    x1 = x0 + W * skala
    y1 = y0 + H * skala
    rysuj = ImageDraw.Draw(obraz)
    font_legendy = ImageFont.load_default(size=14)
    y_legendy = y1 + 29
    szerokosc = (x1 - x0) / len(VIRIDIS)
    for numer in range(len(VIRIDIS)):
        lewa = x0 + numer * szerokosc
        prawa = x0 + (numer + 1) * szerokosc
        rysuj.rectangle(
            (lewa, y_legendy, prawa, y_legendy + 12),
            fill=PIERWSZY_ZASOB + numer,
        )
    etykieta = f"Zasoby pola: 0{' ' * 6}c_max = {c_max:g}"
    rysuj.text((x0, y_legendy - 20), etykieta, fill=POMOCNICZY, font=font_legendy)
    return obraz, x0, y0, skala


def _narysuj_zasoby(
    rysuj: ImageDraw.ImageDraw,
    zasoby_pol: NDArray[np.float64],
    *,
    x0: float,
    y0: float,
    skala: float,
    c_max: float,
) -> None:
    """Koloruje pola według stałej skali Viridis od 0 do ``c_max``."""
    if c_max > 0:
        poziomy = np.rint(
            np.clip(zasoby_pol, 0.0, c_max) / c_max * (len(VIRIDIS) - 1)
        ).astype(np.int64)
    else:
        poziomy = np.zeros(zasoby_pol.shape, dtype=np.int64)

    for (wiersz, kolumna), poziom in np.ndenumerate(poziomy):
        rysuj.rectangle(
            (
                x0 + kolumna * skala,
                y0 + wiersz * skala,
                x0 + (kolumna + 1) * skala,
                y0 + (wiersz + 1) * skala,
            ),
            fill=PIERWSZY_ZASOB + int(poziom),
        )


def _narysuj_siatke(
    rysuj: ImageDraw.ImageDraw,
    H: int,
    W: int,
    *,
    x0: float,
    y0: float,
    skala: float,
) -> None:
    """Rysuje granice planszy i, przy dostatecznej skali, jej pól."""
    x1 = x0 + W * skala
    y1 = y0 + H * skala
    rysuj.rectangle((x0, y0, x1, y1), outline=SIATKA)
    if skala >= 5:
        for wiersz in range(1, H):
            y = y0 + wiersz * skala
            rysuj.line((x0, y, x1, y), fill=SIATKA)
        for kolumna in range(1, W):
            x = x0 + kolumna * skala
            rysuj.line((x, y0, x, y1), fill=SIATKA)
