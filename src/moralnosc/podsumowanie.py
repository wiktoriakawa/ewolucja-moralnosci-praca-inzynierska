"""Podsumowanie pojedynczego przebiegu dla GUI, liczone bez otwierania okna."""

import csv
from dataclasses import dataclass
import json
from pathlib import Path
import shutil


OKNO_PODSUMOWANIA = 10
PLIKI_DO_ZAPISU = ("pokolenia.csv", "agenci.csv", "konfiguracja.json")
PLIKI_OPCJONALNE = ("dylematy.csv",)


@dataclass(frozen=True)
class Podsumowanie:
    """Miary z ostatnich pokoleń przebiegu; None, gdy w oknie nie było dylematów.

    S i K liczą wybory agentów, także nieudane próby dzielenia i kradzieży.
    """

    pokolenie_od: int
    pokolenie_do: int
    pokolenia_plan: int
    N: int
    zywi: float
    D: int
    S_D: float | None
    K_D: float | None
    M_pop: float | None
    wymarcie: int | None

    def wiersze(self) -> list[tuple[str, str, str]]:
        """Nazwa, wartość i jedno zdanie objaśnienia dla każdej z czterech liczb."""
        brak = "brak dylematów"
        if self.pokolenie_od == self.pokolenie_do:
            zakres = f"W pokoleniu {self.pokolenie_do}"
        else:
            zakres = f"Średnio w pokoleniach {self.pokolenie_od}–{self.pokolenie_do}"
        return [
            (
                "Żywi na końcu pokolenia",
                _liczba(self.zywi, 1),
                f"{zakres}; każde pokolenie zaczyna {self.N} agentów.",
            ),
            (
                "Udział dzieleń",
                _procent(self.S_D) if self.S_D is not None else brak,
                f"Część z {_calkowita(self.D)} dylematów (sąsiad obok), w których agent wybrał dzielenie.",
            ),
            (
                "Udział kradzieży",
                _procent(self.K_D) if self.K_D is not None else brak,
                "Część dylematów, w których agent wybrał kradzież.",
            ),
            (
                "Moralność populacji (M_pop)",
                _liczba(self.M_pop, 2) if self.M_pop is not None else brak,
                "(wybory dzielenia − wybory kradzieży) / liczba dylematów: od −1 (same kradzieże) do 1 (same dzielenia).",
            ),
        ]

    def opis_wymarcia(self) -> str:
        if self.wymarcie is None:
            return f"Populacja przetrwała wszystkie {self.pokolenia_plan} pokoleń."
        return f"Populacja wymarła w pokoleniu {self.wymarcie} (z planowanych {self.pokolenia_plan})."


def podsumuj_przebieg(katalog_danych: Path, okno: int = OKNO_PODSUMOWANIA) -> Podsumowanie:
    """Liczy podsumowanie z `pokolenia.csv` i `konfiguracja.json` przebiegu.

    Udziały i M_pop liczymy z sum S, K i D w oknie, jak w analizie serii.
    """
    with (katalog_danych / "pokolenia.csv").open(encoding="utf-8", newline="") as plik:
        pokolenia = sorted(csv.DictReader(plik), key=lambda wiersz: int(wiersz["pokolenie"]))
    if not pokolenia:
        raise ValueError("Plik pokolenia.csv nie zawiera żadnego pokolenia.")
    cfg = json.loads((katalog_danych / "konfiguracja.json").read_text(encoding="utf-8"))["konfiguracja"]

    w_oknie = pokolenia[-okno:]
    s, k, d = (sum(int(wiersz[kolumna]) for wiersz in w_oknie) for kolumna in ("S", "K", "D"))
    ostatnie = pokolenia[-1]
    return Podsumowanie(
        pokolenie_od=int(w_oknie[0]["pokolenie"]),
        pokolenie_do=int(ostatnie["pokolenie"]),
        pokolenia_plan=int(cfg["przebieg"]["pokolenia"]),
        N=int(cfg["populacja"]["N"]),
        zywi=sum(int(wiersz["zywi_koniec"]) for wiersz in w_oknie) / len(w_oknie),
        D=d,
        S_D=s / d if d else None,
        K_D=k / d if d else None,
        M_pop=(s - k) / d if d else None,
        wymarcie=int(ostatnie["pokolenie"]) if int(ostatnie["zywi_koniec"]) == 0 else None,
    )


def kopiuj_wyniki(katalog_danych: Path, cel: Path, *, nadpisz: bool = False) -> list[Path]:
    """Kopiuje pliki wyników do folderu `cel`; bez `nadpisz` nie zmienia istniejących plików.

    Gdy w `cel` leży plik opcjonalny, którego ten przebieg nie zapisał, zgłasza ValueError:
    zestaw zawierałby pliki z dwóch przebiegów.
    """
    pliki = [katalog_danych / nazwa for nazwa in PLIKI_DO_ZAPISU]
    brakujace = [plik.name for plik in pliki if not plik.is_file()]
    if brakujace:
        raise FileNotFoundError(f"Brak plików wyników: {', '.join(brakujace)}")
    for nazwa in PLIKI_OPCJONALNE:
        if (katalog_danych / nazwa).is_file():
            pliki.append(katalog_danych / nazwa)
        elif (cel / nazwa).exists():
            raise ValueError(f"W folderze jest {nazwa} z innego przebiegu. Wybierz inny folder.")

    istniejace = [plik.name for plik in pliki if (cel / plik.name).exists()]
    if istniejace and not nadpisz:
        raise FileExistsError(", ".join(istniejace))
    return [Path(shutil.copy2(plik, cel / plik.name)) for plik in pliki]


def _calkowita(wartosc: int) -> str:
    return f"{wartosc:,}".replace(",", "\u00a0")


def _liczba(wartosc: float, miejsca: int) -> str:
    return f"{wartosc:.{miejsca}f}".replace(".", ",").replace("-", "−")


def _procent(wartosc: float) -> str:
    return f"{_liczba(100 * wartosc, 1)} %"
