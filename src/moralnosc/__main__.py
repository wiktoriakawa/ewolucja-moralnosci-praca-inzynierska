"""Interfejs wiersza poleceń pakietu moralnosc."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import re
import sys

from moralnosc.konfiguracja import BladKonfiguracji, wczytaj_konfiguracje
from moralnosc.petla import uruchom_przebieg
from moralnosc.seria import BladSerii, wykonaj_serie, wczytaj_serie
from moralnosc.zapis import przygotuj_zapis


PLIKI_WYNIKOW = ("konfiguracja.json", "pokolenia.csv", "agenci.csv", "dylematy.csv")
NAZWA_GIF = re.compile(r"pokolenie_[0-9]{3,}\.gif", re.IGNORECASE)


@contextmanager
def _blokada_przebiegu(katalog: Path):
    """Rezerwuje katalog na czas zapisu. System zwalnia blokadę także po awarii."""
    katalog = katalog.resolve()
    katalog.parent.mkdir(parents=True, exist_ok=True)
    sciezka = katalog.parent / f".{katalog.name}.przebieg.lock"
    # Plik jest wspólnym punktem blokady i musi pozostać między uruchomieniami.
    with sciezka.open("ab") as plik:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(plik.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(plik, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as blad:
            raise OSError(f"Katalog {katalog} jest zajęty przez inny przebieg: {blad}") from blad
        yield


def _zabezpiecz_wyniki(katalog: Path, *, nadpisz: bool, animacja: bool) -> None:
    if katalog.exists() and not katalog.is_dir():
        raise NotADirectoryError(f"Ścieżka wyników {katalog} nie jest katalogiem.")
    animacje = katalog / "animacje"
    obcy_katalog = animacje.is_symlink() or animacje.is_junction()
    if animacja and (obcy_katalog or (animacje.exists() and not animacje.is_dir())):
        raise OSError(f"Ścieżka {animacje} musi być zwykłym katalogiem.")

    wyniki = [katalog / nazwa for nazwa in PLIKI_WYNIKOW]
    if not obcy_katalog and animacje.is_dir():
        wyniki.extend(plik for plik in animacje.iterdir() if NAZWA_GIF.fullmatch(plik.name))
    istniejace = [plik for plik in wyniki if plik.exists() or plik.is_symlink()]
    if istniejace and not nadpisz:
        raise FileExistsError(f"Katalog {katalog} zawiera wyniki. Wybierz inny katalog albo użyj --nadpisz.")
    for plik in istniejace:
        if not (plik.is_symlink() or plik.is_file()):
            raise OSError(f"Nie można zastąpić {plik}: oczekiwano pliku.")
    for plik in istniejace:
        plik.unlink()


def utworz_parser() -> argparse.ArgumentParser:
    """Tworzy parser poleceń programu."""
    parser = argparse.ArgumentParser(prog="python -m moralnosc")
    podpolecenia = parser.add_subparsers(dest="polecenie", required=True)

    przebieg = podpolecenia.add_parser(
        "przebieg",
        help="uruchom jeden przebieg na podstawie pliku TOML",
    )
    przebieg.add_argument("konfiguracja", type=Path, help="sciezka do pliku TOML")
    przebieg.add_argument(
        "--nadpisz", action="store_true", help="zastąp poprzednie wyniki w wybranym katalogu",
    )
    przebieg.add_argument(
        "--animuj-pokolenia", type=int, nargs="+", metavar="N",
        help="numery pokoleń do zapisania jako GIF (od 0)",
    )
    przebieg.add_argument(
        "--fps", type=int, metavar="N",
        help="tempo odtwarzania GIF-a, od 1 do 100 klatek/s (domyślnie 20)",
    )

    seria = podpolecenia.add_parser(
        "seria",
        help="uruchom serię wariantów i ziaren na podstawie pliku TOML",
    )
    seria.add_argument("definicja", type=Path, help="sciezka do definicji serii TOML")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Obsługuje argumenty, uruchamia przebieg i zapisuje jego wyniki."""
    argumenty = utworz_parser().parse_args(argv)

    if argumenty.polecenie == "seria":
        try:
            definicja = wczytaj_serie(argumenty.definicja)
            statusy = wykonaj_serie(definicja)
        except (BladSerii, BladKonfiguracji, OSError) as blad:
            print(f"Blad serii: {blad}", file=sys.stderr)
            return 2

        for status in statusy:
            komunikat = f"{status['id']}: {status['status']}"
            if status["blad"]:
                komunikat += f" ({status['blad']})"
            print(komunikat)
        return 1 if any(status["status"] == "blad" for status in statusy) else 0

    try:
        return _wykonaj_pojedynczy_przebieg(argumenty)
    except KeyboardInterrupt:
        print("Przerwano przebieg (Ctrl+C).", file=sys.stderr)
        return 130


def _wykonaj_pojedynczy_przebieg(argumenty: argparse.Namespace) -> int:
    try:
        cfg = wczytaj_konfiguracje(argumenty.konfiguracja)
    except (BladKonfiguracji, OSError) as blad:
        print(f"Blad konfiguracji: {blad}", file=sys.stderr)
        return 2

    pokolenia = set(argumenty.animuj_pokolenia or [])
    if not pokolenia and argumenty.fps is not None:
        print("Opcja --fps wymaga --animuj-pokolenia.", file=sys.stderr)
        return 2

    nagranie = None
    katalog = Path(cfg["zapis"]["katalog"])
    try:
        if pokolenia:
            from moralnosc.animacja import NagraniePokolen

            ostatnie = cfg["przebieg"]["pokolenia"] - 1
            if not all(0 <= pokolenie <= ostatnie for pokolenie in pokolenia):
                raise ValueError(f"Numery nagrywanych pokoleń muszą być w zakresie 0–{ostatnie}.")
            nagranie = NagraniePokolen(
                katalog / "animacje",
                pokolenia,
                c_max=cfg["zasoby"]["c_max"],
                fps=20 if argumenty.fps is None else argumenty.fps,
            )
    except (ValueError, OSError) as blad:
        print(f"Błąd ustawień animacji: {blad}", file=sys.stderr)
        return 2

    try:
        with _blokada_przebiegu(katalog):
            _zabezpiecz_wyniki(katalog, nadpisz=argumenty.nadpisz, animacja=nagranie is not None)
            zapisz_wyniki = przygotuj_zapis(cfg)
            liczba_pokolen = cfg["przebieg"]["pokolenia"]

            def po_pokoleniu(stan, pomiar, maska, awaryjny):
                zapisz_wyniki(stan, pomiar, maska, awaryjny)
                print(f"Zakończono pokolenie {stan.pokolenie} (z zakresu 0–{liczba_pokolen - 1}).", flush=True)
                if nagranie is not None:
                    sciezka = nagranie.zapisz_gif(stan)
                    if sciezka is not None:
                        print(f"Zapisano GIF: {sciezka}")

            stan = uruchom_przebieg(
                cfg,
                po_pokoleniu=po_pokoleniu,
                po_klatce=nagranie.zapamietaj_klatke if nagranie is not None else None,
            )
    except OSError as blad:
        print(f"Blad zapisu: {blad}", file=sys.stderr)
        return 2

    nieosiagniete = sorted(pokolenie for pokolenie in pokolenia if pokolenie > stan.pokolenie)
    if nieosiagniete:
        print(f"Wymarcie populacji: pominięto animacje pokoleń {nieosiagniete}.")

    print(f"Zakonczono przebieg na pokoleniu {stan.pokolenie}.")
    print(f"Wyniki zapisano w: {cfg['zapis']['katalog']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
