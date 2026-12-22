"""Czy agenci pchają ścianę (decyzja 12 z #64)? Powtarza wybrane przebiegi i liczy nieudane ruchy (#77).

Pliki CSV nie zapisują, czy ruch się udał, dlatego przebieg liczymy jeszcze raz z tej samej
konfiguracji i ziarna, a zgodność z zapisanym `pokolenia.csv` sprawdzamy przed podaniem wyniku.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from moralnosc.petla import uruchom_przebieg
from moralnosc.stan import KIERUNKI, RUCH_E, RUCH_N, RUCH_S, RUCH_W


RUCHY = (RUCH_N, RUCH_E, RUCH_S, RUCH_W)
OKNO = 20  # jak w planie, sekcja 3
WARIANTY = (("A", "k1_R2"), ("C_ruch", "ruch0.25"), ("C_ruch", "ruch0.5"))  # koszt ruchu 0; 0,25; 0,5
LICZBA_ZIAREN = 5


class LicznikRuchow:
    """Obsługa klatek: w pokoleniach od `od_pokolenia` liczy akcje, ruchy i ruchy zablokowane."""

    def __init__(self, od_pokolenia: int) -> None:
        self.od_pokolenia = od_pokolenia
        self.akcje = self.ruchy = self.sciana = self.zajete = 0
        self._pozycje = self._zywi = None

    def __call__(self, stan, akcje, pomiar) -> None:
        if stan.pokolenie < self.od_pokolenia:
            return
        if akcje is not None:
            ruch = self._zywi & np.isin(akcje, RUCHY)
            bez_zmiany = ruch & (stan.pozycje == self._pozycje).all(axis=1)
            cele = self._pozycje[bez_zmiany] + KIERUNKI[akcje[bez_zmiany]]
            poza_plansza = ((cele < 0) | (cele >= stan.zajetosc.shape)).any(axis=1)
            self.akcje += int(self._zywi.sum())
            self.ruchy += int(ruch.sum())
            self.sciana += int(poza_plansza.sum())
            self.zajete += int((~poza_plansza).sum())
        self._pozycje, self._zywi = stan.pozycje.copy(), stan.zywy.copy()


def policz_przebieg(katalog: Path, okno: int = OKNO) -> dict[str, float]:
    """Powtarza przebieg z `katalog` i zwraca udziały ruchów w ścianę i na zajęte pole w oknie."""
    cfg = json.loads((katalog / "konfiguracja.json").read_text(encoding="utf-8"))["konfiguracja"]
    od_pokolenia = cfg["przebieg"]["pokolenia"] - okno
    zapisane = pd.read_csv(katalog / "pokolenia.csv").set_index("pokolenie")
    licznik = LicznikRuchow(od_pokolenia)
    zywi = {}
    uruchom_przebieg(
        cfg, po_klatce=licznik,
        po_pokoleniu=lambda stan, *_: zywi.update({stan.pokolenie: int(stan.zywy.sum())}),
    )
    ruchy = zapisane.loc[zapisane.index >= od_pokolenia, [f"akcja_{kod}" for kod in RUCHY]].to_numpy().sum()
    if zywi != zapisane["zywi_koniec"].to_dict() or licznik.ruchy != ruchy:
        raise ValueError(f"{katalog.name}: powtórzony przebieg różni się od zapisanego")
    zablokowane = licznik.sciana + licznik.zajete
    return {
        "udzial_ruchu": licznik.ruchy / licznik.akcje if licznik.akcje else np.nan,
        "sciana_w_akcjach": licznik.sciana / licznik.akcje if licznik.akcje else np.nan,
        "sciana_w_ruchach": licznik.sciana / licznik.ruchy if licznik.ruchy else np.nan,
        "zablokowane_w_ruchach": zablokowane / licznik.ruchy if licznik.ruchy else np.nan,
    }


def main(argv: list[str] | None = None) -> int:
    for strumien in (sys.stdout, sys.stderr):
        ustaw_kodowanie = getattr(strumien, "reconfigure", None)
        if ustaw_kodowanie is not None:
            ustaw_kodowanie(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Udział ruchów w ścianę przy koszcie ruchu 0; 0,25 i 0,5.")
    parser.add_argument("katalog", nargs="?", type=Path, default=Path("wyniki/KM4"))
    parser.add_argument("--wyjscie", type=Path, default=Path("wyniki/analiza/KM4-docelowe"))
    parser.add_argument("--ziarna", type=int, default=LICZBA_ZIAREN, help="ile pierwszych ziaren wariantu")
    parser.add_argument("--okno", type=int, default=OKNO)
    args = parser.parse_args(argv)
    rekordy = []
    try:
        for seria, wariant in WARIANTY:
            przebiegi = sorted((args.katalog / seria).glob(f"{seria}_{wariant}_z*"))[:args.ziarna]
            if not przebiegi:
                raise ValueError(f"brak przebiegów {seria}/{wariant} w {args.katalog}")
            for przebieg in przebiegi:
                rekordy.append({"seria": seria, "wariant": wariant, "przebieg": przebieg.name,
                                **policz_przebieg(przebieg, args.okno)})
                print(f"{przebieg.name}: policzony, zgodny z zapisanym", flush=True)
    except (OSError, ValueError, KeyError) as blad:
        print(f"Błąd liczenia ruchów w ścianę: {blad}", file=sys.stderr)
        return 2
    args.wyjscie.mkdir(parents=True, exist_ok=True)
    tabela = pd.DataFrame(rekordy)
    tabela.to_csv(args.wyjscie / "pchanie_sciany.csv", index=False)
    print(tabela.groupby(["seria", "wariant"], sort=False).mean(numeric_only=True).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
