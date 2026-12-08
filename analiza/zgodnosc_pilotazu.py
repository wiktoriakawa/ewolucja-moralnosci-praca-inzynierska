"""Porównanie pokoleń serii E2–E4 z archiwalnym pilotażem KM4."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


LICZNIKI = ("zywi_koniec", "zakwalifikowani", "S", "K", "D")
SONDA_PILOTAZU = ("s_dziel", "s_kradnij", "s_zbierz", "s_ruch", "sam_zbierz", "sam_ruch")
TOLERANCJA_FLOAT = 1e-12


def porownaj_serie(katalog: Path, archiwum: Path) -> list[tuple[str, int, list[str]]]:
    """Zwraca porównane pokolenia i wykryte rozbieżności dla każdego przebiegu."""
    statusy = pd.read_csv(katalog / "status.csv", usecols=["id", "wariant", "ziarno", "status", "katalog"])
    if statusy.empty or not statusy["status"].eq("zakonczony").all():
        raise ValueError("status.csv musi zawierać wyłącznie zakończone przebiegi")
    if statusy.duplicated(["wariant", "ziarno"]).any():
        raise ValueError("status.csv zawiera powtórzoną parę wariant–ziarno")

    klucze = ["wariant", "ziarno", "pokolenie"]
    pilotaz = pd.read_csv(archiwum).rename(
        columns={"zywi": "zywi_koniec", "rodzice": "zakwalifikowani", "rho": "roznorodnosc"}
    )
    brakujace = set((*klucze, *LICZNIKI, "roznorodnosc")) - set(pilotaz.columns)
    if brakujace:
        raise ValueError(f"{archiwum.name}: brak kolumn {', '.join(sorted(brakujace))}")

    # Nazwa archiwalnego wariantu E2 zawiera znak niedozwolony w trybie serii.
    pilotaz["wariant"] = pilotaz["wariant"].replace({"top30+skale": "top30_skale"})
    if pilotaz.duplicated(klucze).any():
        raise ValueError(f"{archiwum.name}: powtórzone pokolenie dla wariantu i ziarna")

    miary_float = ["roznorodnosc", *(nazwa for nazwa in SONDA_PILOTAZU if nazwa in pilotaz)]
    kolumny = ["pokolenie", *LICZNIKI, *miary_float]
    wyniki = []
    for status in statusy.itertuples(index=False):
        katalog_przebiegu = Path(status.katalog)
        with (katalog_przebiegu / "konfiguracja.json").open(encoding="utf-8") as plik:
            limit = json.load(plik)["konfiguracja"]["przebieg"]["pokolenia"]
        maska = (
            pilotaz["wariant"].eq(status.wariant)
            & pilotaz["ziarno"].eq(status.ziarno)
            & pilotaz["pokolenie"].lt(limit)
        )
        wzorzec = pilotaz.loc[maska, kolumny].set_index("pokolenie").sort_index()
        wynik = (
            pd.read_csv(katalog_przebiegu / "pokolenia.csv", usecols=kolumny)
            .set_index("pokolenie")
            .sort_index()
        )
        if wynik.empty or not wynik.index.equals(wzorzec.index):
            wyniki.append((status.id, 0, ["niezgodna lista pokoleń"]))
            continue

        bledy = []
        for kolumna in LICZNIKI:
            rozne = wynik.index[wynik[kolumna].ne(wzorzec[kolumna])]
            if len(rozne):
                bledy.append(f"{kolumna}: rozbieżność w pokoleniu {rozne[0]}")
        for kolumna in miary_float:
            rozne = wynik.index[~np.isclose(
                wynik[kolumna], wzorzec[kolumna], rtol=0.0, atol=TOLERANCJA_FLOAT
            )]
            if len(rozne):
                bledy.append(f"{kolumna}: rozbieżność w pokoleniu {rozne[0]}")
        wyniki.append((status.id, len(wynik), bledy))
    return wyniki


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Porównaj serię E2, E3 lub E4 z pilotażem KM4.")
    parser.add_argument("katalog", type=Path, help="katalog serii z plikiem status.csv")
    parser.add_argument("archiwum", type=Path, help="archiwalny plik E2.csv, E3.csv lub E4.csv")
    args = parser.parse_args(argv)
    try:
        wyniki = porownaj_serie(args.katalog, args.archiwum)
    except (OSError, ValueError, TypeError, KeyError) as blad:
        print(f"Błąd porównania: {blad}", file=sys.stderr)
        return 2
    for identyfikator, pokolenia, bledy in wyniki:
        opis = ", ".join(bledy) if bledy else f"OK ({pokolenia} pokoleń)"
        print(f"{identyfikator}: {opis}")
    return int(any(bledy for _, _, bledy in wyniki))


if __name__ == "__main__":
    raise SystemExit(main())
