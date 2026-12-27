"""Strumieniowy zapis konfiguracji i wyników przebiegu."""

from collections.abc import Iterator
from contextlib import contextmanager
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import subprocess
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

from moralnosc.petla import ObslugaPokolenia
from moralnosc.pomiar import (
    KOLUMNY_DYLEMATY,
    KOLUMNY_SONDY_AGENCI,
    KOLUMNY_SONDY_POKOLENIA,
    Pomiar,
)
from moralnosc.stan import LICZBA_AKCJI, Stan


PLIKI_WYNIKOW = ("konfiguracja.json", "pokolenia.csv", "agenci.csv", "dylematy.csv")


@contextmanager
def zablokuj_katalog_wynikow(katalog: Path) -> Iterator[None]:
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


KOLUMNY_POKOLENIA = (
    "pokolenie",
    "zywi_koniec",
    "przezywalnosc",
    "zakwalifikowani",
    "awaryjny",
    "roznorodnosc",
    "S",
    "K",
    "N_o",
    "D",
    *(f"akcja_{akcja}" for akcja in range(LICZBA_AKCJI)),
    *KOLUMNY_SONDY_POKOLENIA,
)

KOLUMNY_AGENCI = (
    "pokolenie",
    "id",
    "id_rodzica",
    "S",
    "K",
    "N_o",
    "D",
    "liczba_otrzymanych_darow",
    "wartosc_otrzymanych_darow",
    "wartosc_przekazanych_darow",
    "liczba_kradziezy_jako_ofiara",
    "wartosc_kradziezy_jako_ofiara",
    "zasoby_koniec",
    "kwalifikacja",
    "krok_smierci",
    "przyczyna_smierci",
    *KOLUMNY_SONDY_AGENCI,
)

def _commit_repozytorium() -> str:
    """Zwraca identyfikator wersji kodu, która wygenerowała wyniki.

    Identyfikator commita pozwala odróżnić przebiegi wykonane z tą samą
    konfiguracją i ziarnem, ale przez różne wersje programu. Gdy Git nie
    jest dostępny, zapisuje bezpieczną wartość ``"nieznany"``.
    """
    katalog_repo = Path(__file__).resolve().parents[2]
    try:
        wynik = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--abbrev=40"],
            cwd=katalog_repo,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "nieznany"
    return wynik.stdout.strip() if wynik.returncode == 0 else "nieznany"


def zapisz_konfiguracje(cfg: dict, katalog: str | Path) -> Path:
    """Zapisuje konfigurację i metadane przebiegu do czytelnego pliku JSON."""
    katalog = Path(katalog)
    katalog.mkdir(parents=True, exist_ok=True)
    sciezka = katalog / "konfiguracja.json"
    dane = {
        "konfiguracja": cfg,
        "metadane": {
            "data_uruchomienia": datetime.now().astimezone().isoformat(),
            "commit": _commit_repozytorium(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
    }
    tymczasowa = None
    try:
        # Awaria przed podmianą zostawia pusty katalog przebiegu albo poprzedni JSON.
        sciezka_tmp = katalog.resolve().parent / f".konfiguracja-{uuid4().hex}.tmp"
        # Tryb „x” tworzy plik wyłącznie dla tego zapisu z prawami zgodnymi z umask.
        with sciezka_tmp.open("x", encoding="utf-8") as plik:
            tymczasowa = sciezka_tmp
            json.dump(dane, plik, ensure_ascii=False, indent=2)
            plik.write("\n")
        tymczasowa.replace(sciezka)
    finally:
        if tymczasowa is not None:
            tymczasowa.unlink(missing_ok=True)
    return sciezka


def _utworz_csv(sciezka: Path, kolumny: tuple[str, ...]) -> None:
    """Rozpoczyna nowy plik CSV i zapisuje jego nagłówek."""
    with sciezka.open("w", encoding="utf-8", newline="") as plik:
        csv.DictWriter(plik, fieldnames=kolumny).writeheader()


def _dopisz_wiersze(
    sciezka: Path,
    kolumny: tuple[str, ...],
    wiersze: list[dict[str, object]],
) -> None:
    """Dopisuje wiersze do istniejącego pliku CSV."""
    if not wiersze:
        return
    with sciezka.open("a", encoding="utf-8", newline="") as plik:
        csv.DictWriter(plik, fieldnames=kolumny).writerows(wiersze)


def zapisz_pokolenie(
    stan: Stan,
    pomiar: Pomiar,
    maska_rodzicow: NDArray[np.bool_],
    awaryjny: bool,
    *,
    katalog: str | Path,
    zapisuj_dylematy: bool = True,
) -> None:
    """Dopisuje zakończone pokolenie do CSV, opcjonalnie z dylematami."""
    katalog = Path(katalog)
    liczba_agentow = stan.zywy.size
    zywi_koniec = int(stan.zywy.sum())
    # Bez wariantu awaryjnego maska rodziców jest maską kwalifikacji. Wariant
    # awaryjny oznacza, że progu T nie osiągnął żaden agent.
    kwalifikacja = np.zeros_like(maska_rodzicow) if awaryjny else maska_rodzicow

    wiersz_pokolenia: dict[str, object] = {
        "pokolenie": stan.pokolenie,
        "zywi_koniec": zywi_koniec,
        "przezywalnosc": zywi_koniec / liczba_agentow,
        "zakwalifikowani": int(kwalifikacja.sum()),
        "awaryjny": awaryjny,
        "roznorodnosc": pomiar.roznorodnosc,
        "S": int(pomiar.S.sum()),
        "K": int(pomiar.K.sum()),
        "N_o": int(pomiar.N_o.sum()),
        "D": int(pomiar.D.sum()),
    }
    wiersz_pokolenia.update(
        {f"akcja_{akcja}": int(licznik) for akcja, licznik in enumerate(pomiar.akcje_licznik)}
    )
    sonda = pomiar.sonda
    if sonda is not None:
        wiersz_pokolenia.update(sonda.pokolenie)

    wiersze_agentow = [
        {
            "pokolenie": stan.pokolenie,
            "id": int(stan.ids[i]),
            "id_rodzica": int(stan.rodzic[i]),
            "S": int(pomiar.S[i]),
            "K": int(pomiar.K[i]),
            "N_o": int(pomiar.N_o[i]),
            "D": int(pomiar.D[i]),
            "liczba_otrzymanych_darow": int(
                pomiar.liczba_otrzymanych_darow[i]
            ),
            "wartosc_otrzymanych_darow": float(
                pomiar.wartosc_otrzymanych_darow[i]
            ),
            "wartosc_przekazanych_darow": float(
                pomiar.wartosc_przekazanych_darow[i]
            ),
            "liczba_kradziezy_jako_ofiara": int(
                pomiar.liczba_kradziezy_jako_ofiara[i]
            ),
            "wartosc_kradziezy_jako_ofiara": float(
                pomiar.wartosc_kradziezy_jako_ofiara[i]
            ),
            "zasoby_koniec": float(stan.zasoby_agentow[i]),
            "kwalifikacja": bool(kwalifikacja[i]),
            "krok_smierci": int(pomiar.krok_smierci[i]),
            "przyczyna_smierci": int(pomiar.przyczyna_smierci[i]),
        }
        for i in range(liczba_agentow)
    ]
    if sonda is not None:
        for i, wiersz in enumerate(wiersze_agentow):
            wiersz["s_dziel"] = float(sonda.s_dziel[i])
            wiersz["s_kradnij"] = float(sonda.s_kradnij[i])
    _dopisz_wiersze(katalog / "agenci.csv", KOLUMNY_AGENCI, wiersze_agentow)
    if zapisuj_dylematy:
        _dopisz_wiersze(
            katalog / "dylematy.csv",
            KOLUMNY_DYLEMATY,
            pomiar.zdarzenia,
        )

    # Pełny wiersz podsumowania potwierdza, że szczegóły już zapisano.
    _dopisz_wiersze(
        katalog / "pokolenia.csv",
        KOLUMNY_POKOLENIA,
        [wiersz_pokolenia],
    )


def przygotuj_zapis(cfg: dict) -> ObslugaPokolenia:
    """Przygotowuje katalog wyników i zwraca callback zapisu pokoleń.

    Rozpoczyna od nowa włączone pliki CSV. Przy wyłączonym zapisie dylematów
    wykrywa stary plik dylematów przed nadpisaniem innych wyników.
    """
    katalog = Path(cfg["zapis"]["katalog"])
    zapisuj_dylematy = cfg["zapis"].get("dylematy", True)
    sciezka_dylematow = katalog / "dylematy.csv"
    if not zapisuj_dylematy and (
        sciezka_dylematow.exists() or sciezka_dylematow.is_symlink()
    ):
        raise FileExistsError(
            f"{sciezka_dylematow} już istnieje. Wybierz inny katalog wyników "
            "dla przebiegu z zapis.dylematy = false."
        )
    katalog.mkdir(parents=True, exist_ok=True)
    zapisz_konfiguracje(cfg, katalog)
    pliki_csv = [
        (katalog / "pokolenia.csv", KOLUMNY_POKOLENIA),
        (katalog / "agenci.csv", KOLUMNY_AGENCI),
    ]
    if zapisuj_dylematy:
        pliki_csv.append((sciezka_dylematow, KOLUMNY_DYLEMATY))
    for sciezka, kolumny in pliki_csv:
        _utworz_csv(sciezka, kolumny)

    # Ta funkcja jest konkretnym callbackiem `po_pokoleniu`. Jako domknięcie
    # pamięta `katalog`, więc pętla przekazuje jej tylko dane właśnie
    # zakończonego pokolenia.
    def po_pokoleniu(
        stan: Stan,
        pomiar: Pomiar,
        maska_rodzicow: NDArray[np.bool_],
        awaryjny: bool,
    ) -> None:
        rozmiary_przed_zapisem = {
            sciezka: sciezka.stat().st_size for sciezka, _ in pliki_csv
        }
        try:
            zapisz_pokolenie(
                stan,
                pomiar,
                maska_rodzicow,
                awaryjny,
                katalog=katalog,
                zapisuj_dylematy=zapisuj_dylematy,
            )
        except KeyboardInterrupt:
            for sciezka, rozmiar in rozmiary_przed_zapisem.items():
                with sciezka.open("r+b") as plik:
                    plik.truncate(rozmiar)
            raise

    # Zwracamy funkcję bez jej wywoływania. Uruchomi ją `uruchom_przebieg`
    # osobno po każdym pokoleniu.
    return po_pokoleniu
