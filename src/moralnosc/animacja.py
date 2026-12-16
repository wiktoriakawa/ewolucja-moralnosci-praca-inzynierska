"""Nagrywanie pozycji żywych agentów i eksport GIF-ów po pokoleniu."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from matplotlib import get_data_path
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from moralnosc.pomiar import Pomiar
from moralnosc.stan import DZIEL, KRADNIJ, NIC, RUCH_N, ZBIERZ, Stan


# Obraz paletowy jest lżejszy od RGB przy składaniu setek klatek GIF-a.
TLO, TEKST, POMOCNICZY, ZBIERANIE, RUCH, DAR, KRADZIEZ, BEZ_AKCJI = range(8)
PIERWSZY_ZASOB = 8
KOLOR_AGENTA = (151, 160, 170)
KOLORY_ZASOBOW = tuple((19 + 3 * i, 33 + 6 * i, 29 + 4 * i) for i in range(16))
KOLORY_AKCJI = (RUCH, RUCH, RUCH, RUCH, ZBIERANIE, DAR, KRADZIEZ, BEZ_AKCJI)
LEGENDA_AKCJI = (
    (ZBIERZ, "zbieranie"), (RUCH_N, "ruch"), (DZIEL, "dar"),
    (KRADNIJ, "kradzież"), (NIC, "nic"),
)
PALETA = [
    18, 22, 27,    # tło
    245, 248, 252, # nagłówek
    166, 175, 186, # podpisy
    241, 245, 249, # zbieranie
    75, 163, 250,  # ruch
    255, 209, 66,  # dar
    255, 86, 90,   # kradzież
    *KOLOR_AGENTA,
    *(skladowa for kolor in KOLORY_ZASOBOW for skladowa in kolor),
]


@dataclass(slots=True, frozen=True)
class Klatka:
    krok: int
    pozycje: NDArray[np.int64]
    zasoby_pol: NDArray[np.float64]
    akcje: NDArray[np.int64] | None
    dary: int
    kradzieze: int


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

    def zapamietaj_klatke(
        self,
        stan: Stan,
        akcje: NDArray[np.int64] | None = None,
        pomiar: Pomiar | None = None,
    ) -> None:
        """Zapisuje pozycje i zasoby pól w wybranych pokoleniach."""
        if stan.pokolenie in self.pokolenia:
            self._klatki.append(Klatka(
                stan.krok,
                stan.pozycje[stan.zywy],
                stan.zasoby_pol.copy(),
                None if akcje is None else akcje[stan.zywy],
                0 if pomiar is None else int(pomiar.liczba_otrzymanych_darow.sum()),
                0 if pomiar is None else int(pomiar.liczba_kradziezy_jako_ofiara.sum()),
            ))

    def zapisz_gif(self, stan: Stan) -> Path | None:
        """Zapisuje klatki zakończonego pokolenia i zwalnia ich pamięć."""
        if stan.pokolenie not in self.pokolenia or not self._klatki:
            return None

        self.katalog.mkdir(parents=True, exist_ok=True)
        sciezka = self.katalog / f"pokolenie_{stan.pokolenie:03d}.gif"
        katalog_fontow = Path(get_data_path()) / "fonts" / "ttf"
        font_naglowka = ImageFont.truetype(katalog_fontow / "DejaVuSans-Bold.ttf", size=21)
        font_podpisu = ImageFont.truetype(katalog_fontow / "DejaVuSans.ttf", size=15)
        tlo, x0, y0, skala = _narysuj_plansze(
            *stan.zajetosc.shape,
            c_max=self.c_max,
            font_legendy=font_podpisu,
        )

        def narysuj(klatka: Klatka) -> Image.Image:
            obraz = tlo.copy()
            _narysuj_zasoby(
                obraz,
                klatka.zasoby_pol,
                x0=x0,
                y0=y0,
                skala=skala,
                c_max=self.c_max,
            )
            rysuj = ImageDraw.Draw(obraz)
            rysuj.text((20, 13), f"Pokolenie {stan.pokolenie}", fill=TEKST, font=font_naglowka)
            # Numer kroku odróżnia także klatki o tych samych pozycjach.
            rysuj.text(
                (21, 41),
                f"Żywi: {len(klatka.pozycje)}   ·   Dary: {klatka.dary}   ·   Kradzieże: {klatka.kradzieze}",
                fill=POMOCNICZY,
                font=font_podpisu,
            )
            rysuj.text(
                (obraz.width - 20, 18), f"Krok {klatka.krok}/{stan.krok}",
                anchor="rt", fill=POMOCNICZY, font=font_podpisu,
            )
            promien = min(7, max(0.5, 0.29 * skala))
            for i, (wiersz, kolumna) in enumerate(klatka.pozycje):
                x = x0 + (kolumna + 0.5) * skala
                y = y0 + (wiersz + 0.5) * skala
                kolor = BEZ_AKCJI if klatka.akcje is None else KOLORY_AKCJI[klatka.akcje[i]]
                rysuj.rectangle(
                    (x - promien, y - promien, x + promien, y + promien),
                    fill=kolor,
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
    font_legendy: ImageFont.FreeTypeFont,
) -> tuple[Image.Image, float, float, float]:
    """Tworzy stałe tło, legendę i skalę wspólną dla obu osi planszy."""
    obszar_planszy = 448
    margines = 20
    obraz = Image.new("P", (obszar_planszy + 2 * margines, obszar_planszy + 122), TLO)
    obraz.putpalette(PALETA)
    skala = obszar_planszy / max(H, W)
    x0 = margines + (obszar_planszy - W * skala) / 2
    y0 = 62 + (obszar_planszy - H * skala) / 2
    y1 = y0 + H * skala
    rysuj = ImageDraw.Draw(obraz)
    x_legendy = margines
    y_legendy = round(y1) + 13
    for akcja, etykieta in LEGENDA_AKCJI:
        rysuj.rectangle((x_legendy, y_legendy + 2, x_legendy + 10, y_legendy + 12), fill=KOLORY_AKCJI[akcja])
        rysuj.text((x_legendy + 16, y_legendy), etykieta, fill=TEKST, font=font_legendy)
        x_legendy += round(rysuj.textlength(etykieta, font=font_legendy)) + 31
    rysuj.text(
        (margines, y_legendy + 22),
        f"Tło: zasoby pola (0–{c_max:g}), jaśniej = więcej",
        fill=POMOCNICZY, font=font_legendy,
    )
    return obraz, x0, y0, skala


def _narysuj_zasoby(
    obraz: Image.Image,
    zasoby_pol: NDArray[np.float64],
    *,
    x0: float,
    y0: float,
    skala: float,
    c_max: float,
) -> None:
    """Koloruje pola według stałej zielonej skali od 0 do ``c_max``."""
    if c_max > 0:
        poziomy = np.rint(
            np.clip(zasoby_pol, 0.0, c_max) / c_max * (len(KOLORY_ZASOBOW) - 1)
        ).astype(np.uint8)
    else:
        poziomy = np.zeros(zasoby_pol.shape, dtype=np.uint8)
    pola = Image.fromarray(poziomy + PIERWSZY_ZASOB)
    pola.putpalette(PALETA)
    rozmiar = (max(1, round(pola.width * skala)), max(1, round(pola.height * skala)))
    obraz.paste(pola.resize(rozmiar, Image.Resampling.NEAREST), (round(x0), round(y0)))
