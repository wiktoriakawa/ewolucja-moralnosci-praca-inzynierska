"""Porównanie pokoleń KM4 z archiwalnym pilotażem i ablacją."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


LICZNIKI = ("zywi_koniec", "zakwalifikowani", "S", "K", "D")
SONDA_PILOTAZU = ("s_dziel", "s_kradnij", "s_zbierz", "s_ruch", "sam_zbierz", "sam_ruch")
TOLERANCJA_FLOAT = 1e-12
NAZWY_ARCHIWALNE = {
    "top30+skale": "top30_skale",
    "pelny-tau1": "tau1",
    "pelny-sigma0.2": "sigma02",
    "pelny-top": "bez_top",
    "pelny-skale": "bez_skal",
    "pelny-tau": "tau2",
}


def porownaj_serie(katalog: Path, archiwum: Path) -> list[tuple[str, int | None, list[str]]]:
    """Zwraca liczbę porównanych pokoleń (None przy pominięciu) i rozbieżności."""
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

    pilotaz["wariant"] = pilotaz["wariant"].replace(NAZWY_ARCHIWALNE)
    if pilotaz.duplicated(klucze).any():
        raise ValueError(f"{archiwum.name}: powtórzone pokolenie dla wariantu i ziarna")

    warianty_archiwalne = set(pilotaz["wariant"])
    if not warianty_archiwalne.intersection(statusy["wariant"]):
        raise ValueError(f"{archiwum.name}: brak wspólnych wariantów do porównania")

    miary_float = ["roznorodnosc", *(nazwa for nazwa in SONDA_PILOTAZU if nazwa in pilotaz)]
    kolumny = ["pokolenie", *LICZNIKI, *miary_float]
    wyniki = []
    for status in statusy.itertuples(index=False):
        if status.wariant not in warianty_archiwalne:
            wyniki.append((status.id, None, []))
            continue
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
    parser = argparse.ArgumentParser(description="Porównaj serię KM4 z pilotażem lub ablacją.")
    parser.add_argument("katalog", type=Path, help="katalog serii z plikiem status.csv")
    parser.add_argument("archiwum", type=Path, help="archiwalny CSV z danymi pokoleń")
    args = parser.parse_args(argv)
    try:
        wyniki = porownaj_serie(args.katalog, args.archiwum)
    except (OSError, ValueError, TypeError, KeyError) as blad:
        print(f"Błąd porównania: {blad}", file=sys.stderr)
        return 2
    for identyfikator, pokolenia, bledy in wyniki:
        if pokolenia is None:
            opis = "brak w archiwum – pominięto"
        else:
            opis = ", ".join(bledy) if bledy else f"OK ({pokolenia} pokoleń)"
        print(f"{identyfikator}: {opis}")
    return int(any(bledy for _, _, bledy in wyniki))


if __name__ == "__main__":
    raise SystemExit(main())
