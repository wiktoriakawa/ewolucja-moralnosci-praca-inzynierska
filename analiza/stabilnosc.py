"""Stabilność wniosków CA-2 i CA-3 względem a i D_min (plan_eksperymentow.md, sekcja 6; #77)."""

from collections.abc import Callable
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

from analiza import eksperymenty_wstepne as wstepne


SERIE = ("A", "B", "C")
WARTOSCI_A = (1, 2, 5)
WARTOSCI_D_MIN = (3, 5, 10)
A_GLOWNE, D_MIN_GLOWNE = 2, 5  # wynik główny (Lab02)
PROG_ZAMIANY = 0.05  # mniejsze różnice udziału klas to remis, jak próg pomijalności w planie
KLASY = {"udzial_dzielacych": "dzielący", "udzial_kradnacych": "kradnący"}
SEPARATOR = "__"


def _kolumna(miara: str, d_min: int, a: int | None = None) -> str:
    return SEPARATOR.join((miara, f"D{d_min}", *(() if a is None else (f"a{a}",))))


def miary_kombinacji(
    miary_strategii: Callable[..., dict[str, float]],
    pokolenia: pd.DataFrame, agenci: pd.DataFrame, limit: int, okno: int,
) -> dict[str, float]:
    """Δ_kw dla 9 kombinacji a × D_min; udziały klas dla 3 wartości D_min, bo nie zależą od a."""
    w_oknie = agenci.loc[agenci["pokolenie"].between(limit - okno, limit - 1)]
    wynik = {}
    for a, d_min in product(WARTOSCI_A, WARTOSCI_D_MIN):
        miary = miary_strategii(pokolenia, w_oknie, limit, okno, a=a, d_min=d_min)
        wynik[_kolumna("delta_kw", d_min, a)] = miary["delta_kw"]
        wynik.update({_kolumna(klasa, d_min): miary[klasa] for klasa in KLASY})
    return wynik


def rozdziel(miary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(miary główne, miary kombinacji) – pliki CA-1–CA-4 nie dostają dodatkowych kolumn."""
    dodatkowe = [kolumna for kolumna in miary if SEPARATOR in kolumna]
    return miary.drop(columns=dodatkowe), miary[["seria", "wariant", "ziarno", *dodatkowe]]


def wniosek_ca2(srednia: float, dol: float, gora: float) -> str:
    """Wniosek z planu: znak średniej Δ_kw i to, czy 95% PU obejmuje 0."""
    if np.isnan(srednia):
        return "brak danych"
    znak = "dodatnia" if srednia > 0 else "ujemna"
    return f"{znak}, PU {'obejmuje' if dol <= 0 <= gora else 'nie obejmuje'} 0"


def _od_czego_zalezy(wnioski: pd.DataFrame) -> str:
    """Parametry, przy których zmianie (drugi stały) zmienia się wniosek."""
    zalezy = [
        nazwa for nazwa, staly in (("a", "D_min"), ("D_min", "a"))
        if wnioski.groupby(staly)["wniosek"].nunique().gt(1).any()
    ]
    return " i ".join(zalezy) or "–"


def stabilnosc_ca2(kombinacje: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(Δ_kw z 95% PU w każdej kombinacji, jeden wiersz na wariant z oceną stabilności).

    Klucz bootstrapu nie zależy od kombinacji: a = 2, D_min = 5 daje wynik główny z CA2_delta.csv.
    """
    wiersze, oceny = [], []
    wybrane = kombinacje.loc[kombinacje["seria"].isin(SERIE)]
    for (seria, wariant), grupa in wybrane.groupby(["seria", "wariant"], sort=False):
        wnioski = []
        for a, d_min in product(WARTOSCI_A, WARTOSCI_D_MIN):
            wartosci = grupa[_kolumna("delta_kw", d_min, a)].dropna().to_numpy(dtype=float)
            srednia, dol, gora = np.nan, np.nan, np.nan
            if len(wartosci):
                srednia = wartosci.mean()
                dol, gora = wstepne.przedzial_bootstrap(
                    wartosci, "|".join(("poziom", seria, wariant, "delta_kw")))
            wnioski.append({"seria": seria, "wariant": wariant, "a": a, "D_min": d_min,
                            "srednia": srednia, "pu95_dol": dol, "pu95_gora": gora,
                            "n": len(wartosci), "wniosek": wniosek_ca2(srednia, dol, gora)})
        tabela = pd.DataFrame(wnioski)
        glowny = tabela.loc[tabela["a"].eq(A_GLOWNE) & tabela["D_min"].eq(D_MIN_GLOWNE), "wniosek"].item()
        zgodne = int(tabela["wniosek"].eq(glowny).sum())
        oceny.append({"seria": seria, "wariant": wariant, "wniosek_glowny": glowny,
                      "zgodne_kombinacje": zgodne, "stabilny": zgodne == len(tabela),
                      "zalezy_od": _od_czego_zalezy(tabela)})
        wiersze.append(tabela)
    return pd.concat(wiersze, ignore_index=True), pd.DataFrame(oceny)


def zamiany_kolejnosci(udzialy: pd.DataFrame) -> pd.DataFrame:
    """Pary wariantów, których kolejność przy innym D_min jest odwrotna niż przy D_min = 5.

    `udzialy`: wiersz na wariant, kolumna na D_min. Zamiana jest istotna, gdy choć jedna
    z dwóch różnic udziału przekracza PROG_ZAMIANY; mniejsze traktujemy jako remis.
    """
    rekordy = []
    for d_min in udzialy.columns.drop(D_MIN_GLOWNE):
        for pierwszy, drugi in combinations(udzialy.index, 2):
            glowna = udzialy.at[pierwszy, D_MIN_GLOWNE] - udzialy.at[drugi, D_MIN_GLOWNE]
            inna = udzialy.at[pierwszy, d_min] - udzialy.at[drugi, d_min]
            if np.sign(glowna) != np.sign(inna):
                rekordy.append({"D_min": d_min, "wariant_1": pierwszy, "wariant_2": drugi,
                                "roznica_glowna": glowna, "roznica": inna,
                                "istotna": max(abs(glowna), abs(inna)) > PROG_ZAMIANY})
    return pd.DataFrame(rekordy, columns=["D_min", "wariant_1", "wariant_2", "roznica_glowna",
                                          "roznica", "istotna"])


def stabilnosc_ca3(kombinacje: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(udziały klas dla D_min, zamiany kolejności, ocena na serię i klasę)."""
    wszystkie_udzialy, wszystkie_zamiany, oceny = [], [], []
    for seria, klasa in product(SERIE, KLASY):
        dane = kombinacje.loc[kombinacje["seria"].eq(seria)]
        udzialy = dane.groupby("wariant", sort=False)[
            [_kolumna(klasa, d_min) for d_min in WARTOSCI_D_MIN]
        ].mean().set_axis(list(WARTOSCI_D_MIN), axis=1)
        zamiany = zamiany_kolejnosci(udzialy)
        opis = {"seria": seria, "klasa": KLASY[klasa]}
        istotne = int(zamiany["istotna"].sum())
        oceny.append({**opis, "pary": len(udzialy) * (len(udzialy) - 1) // 2,
                      "zamiany": len(zamiany), "istotne_zamiany": istotne,
                      "stabilna": istotne == 0})
        wszystkie_udzialy.append(
            udzialy.add_prefix("D_min_").reset_index().assign(**opis)
            [["seria", "klasa", "wariant", *(f"D_min_{d}" for d in WARTOSCI_D_MIN)]]
        )
        wszystkie_zamiany.append(zamiany.assign(**opis))
    return (pd.concat(wszystkie_udzialy, ignore_index=True),
            pd.concat(wszystkie_zamiany, ignore_index=True), pd.DataFrame(oceny))


def zapisz(kombinacje: pd.DataFrame, wyjscie: Path) -> None:
    """Tworzy pliki stabilnosc_*.csv i tabele do dokumentu."""
    ca2, oceny_ca2 = stabilnosc_ca2(kombinacje)
    udzialy, zamiany, oceny_ca3 = stabilnosc_ca3(kombinacje)
    ca2.to_csv(wyjscie / "stabilnosc_CA2.csv", index=False)
    oceny_ca2.to_csv(wyjscie / "stabilnosc_CA2_oceny.csv", index=False)
    udzialy.to_csv(wyjscie / "stabilnosc_CA3_udzialy.csv", index=False)
    zamiany.to_csv(wyjscie / "stabilnosc_CA3_zamiany.csv", index=False)
    oceny_ca3.to_csv(wyjscie / "stabilnosc_CA3_oceny.csv", index=False)
    tak_nie = {True: "tak", False: "nie"}
    wstepne.zapisz_tex(
        wyjscie / "stabilnosc_CA2.tex",
        oceny_ca2.assign(stabilny=oceny_ca2["stabilny"].map(tak_nie)),
        ("Seria", "Wariant", r"$\Delta_{kw}$ przy $a = 2$, $D_{min} = 5$", "Zgodne z 9", "Stabilny", "Zależy od"),
        "lllrll",
    )
    wstepne.zapisz_tex(
        wyjscie / "stabilnosc_CA3.tex",
        oceny_ca3.assign(stabilna=oceny_ca3["stabilna"].map(tak_nie)),
        ("Seria", "Klasa", "Pary wariantów", "Zamiany", "Istotne zamiany", "Stabilna"),
        "llrrrl",
    )
