"""Analiza serii docelowych A, B, C i C_ruch: CA-1 i CA-4 (plan_eksperymentow.md, #100)."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analiza import eksperymenty_wstepne as wstepne
from moralnosc.seria import wczytaj_serie


KATALOG_SERII = Path(__file__).resolve().parents[1] / "konfiguracje" / "eksperymenty"
SERIE = ("A", "B", "C", "C_ruch")
OKNO = 20  # pokolenia 180–199 z 200 (plan, sekcja 3)
PROG_POMIJALNOSCI = 0.05  # plan, sekcja 6
UDZIAL_ZGODNYCH = 0.75  # 15 z 20 ziaren (plan, sekcja 6)
MIARY_UDZIALOW = frozenset({"S_D", "K_D", "M_pop", "udzial_ruchu", "udzial_zbierania"})

# Wariant − odniesienie, jak w kolumnie „Wariant odniesienia” planu (sekcja 4).
POROWNANIA = {
    "A": (
        *(("A", f"k{k}_R{r}", "A", f"k1_R{r}") for r in (2, 63) for k in (2, 3, 4, 6, 8)),
        *(("A", f"k{k}_R63", "A", f"k{k}_R2") for k in (1, 2, 3, 4, 6, 8)),
    ),
    "B": (
        *(("B", f"p{p}_R{r}", "B", f"p0_R{r}") for r in (2, 63) for p in ("0.25", "0.5", "0.75", "1")),
        *(("B", f"p{p}_R63", "B", f"p{p}_R2") for p in ("0", "0.25", "0.5", "0.75", "1")),
    ),
    "C": tuple(("C", f"a{a}_k{k}", "C", f"a0.95_k{k}") for k in (1, 4) for a in ("0.85", "2")),
    "C_ruch": tuple(("C_ruch", f"ruch{r}", "A", "k1_R2") for r in ("0.25", "0.5")),
}

MIARY_WYKRESOW = {
    "A": (("S_D", "Udział dzieleń (S/D)"), ("K_D", "Udział kradzieży (K/D)")),
    "B": (("K_D", "Udział kradzieży (K/D)"), ("zywi_srednia", "Średnia liczba żywych")),
    "C": (("M_pop", "Współczynnik moralności $M_{pop}$"), ("udzial_ruchu", "Udział ruchu")),
    "C_ruch": (("udzial_ruchu", "Udział ruchu"), ("zywi_srednia", "Średnia liczba żywych")),
}
KOLUMNY_WYKRESU_CA1 = {"A": 6, "C": 3}


@dataclass(frozen=True)
class Przewidywanie:
    """Sprawdzalna postać przewidywania z planu (sekcja 7).

    Z odniesieniem: różnica w parach wariant − odniesienie; bez: poziom miary względem progu.
    Kierunek "+" / "-": powyżej / poniżej progu (różnicy 0); "0": efekt pomijalny.
    """

    id: str
    miara: str
    kierunek: str
    wariant: tuple[str, str]
    odniesienie: tuple[str, str] | None = None
    prog: float = 0.0


P = Przewidywanie
PRZEWIDYWANIA = (
    # A1: przy R = 2 i k ≥ 4 dzieleń więcej niż przy k = 1.
    *(P("A1", "S_D", "+", ("A", f"k{k}_R2"), ("A", "k1_R2")) for k in (4, 6, 8)),
    # A2: przy R = 63 dzieleń mniej niż przy R = 2 (k ≥ 4) i S/D ≤ 0,05 przy każdym k.
    *(P("A2", "S_D", "-", ("A", f"k{k}_R63"), ("A", f"k{k}_R2")) for k in (4, 6, 8)),
    *(P("A2", "S_D", "-", ("A", f"k{k}_R63"), prog=0.05) for k in (1, 2, 3, 4, 6, 8)),
    # A3: M_pop > 0 przy R = 2 i M_pop < 0 przy R = 63 (k ≥ 4).
    *(P("A3", "M_pop", "+", ("A", f"k{k}_R2")) for k in (4, 6, 8)),
    *(P("A3", "M_pop", "-", ("A", f"k{k}_R63")) for k in (4, 6, 8)),
    # A4: przy R = 63 kradzieży więcej niż przy R = 2 i tym samym k.
    *(P("A4", "K_D", "+", ("A", f"k{k}_R63"), ("A", f"k{k}_R2")) for k in (1, 2, 3, 4, 6, 8)),
    # B1: przy R = 2 kradzież rośnie z p; p = 0,25 bez efektu względem p = 0.
    *(P("B1", "K_D", "+", ("B", f"p{p}_R2"), ("B", "p0_R2")) for p in ("0.5", "0.75", "1")),
    P("B1", "K_D", "0", ("B", "p0.25_R2"), ("B", "p0_R2")),
    # B3: przy R = 63 kradzieży więcej niż przy R = 2 dla p ≥ 0,5.
    *(P("B3", "K_D", "+", ("B", f"p{p}_R63"), ("B", f"p{p}_R2")) for p in ("0.5", "0.75", "1")),
    # B4: przy p = 1 żywych mniej niż przy p = 0.
    P("B4", "zywi_srednia", "-", ("B", "p1_R2"), ("B", "p0_R2")),
    # B5: S/D ≈ 0 w całej serii B (k = 1).
    *(P("B5", "S_D", "0", ("B", f"p{p}_R{r}")) for r in (2, 63) for p in ("0", "0.25", "0.5", "0.75", "1")),
    # C1: przy α = 0,85 więcej ruchu, mniej żywych i mniej żywych po pokoleniu 0 niż przy α = 0,95.
    *(
        P("C1", miara, kierunek, ("C", f"a0.85_k{k}"), ("C", f"a0.95_k{k}"))
        for k in (1, 4)
        for miara, kierunek in (("udzial_ruchu", "+"), ("zywi_srednia", "-"), ("zywi_p0", "-"))
    ),
    # C2: przy α = 2 zbieranie ≥ 95 % akcji, ruch ≤ 5 %, mniej dylematów; przy k = 1 S/D i K/D ≈ 0.
    *(P("C2", "udzial_zbierania", "+", ("C", f"a2_k{k}"), prog=0.95) for k in (1, 4)),
    *(P("C2", "udzial_ruchu", "-", ("C", f"a2_k{k}"), prog=0.05) for k in (1, 4)),
    *(P("C2", "D", "-", ("C", f"a2_k{k}"), ("C", f"a0.95_k{k}")) for k in (1, 4)),
    *(P("C2", miara, "0", ("C", "a2_k1")) for miara in ("S_D", "K_D")),
    # C3: przy k = 4 dar słabnie przy α = 2.
    P("C3", "S_D", "-", ("C", "a2_k4"), ("C", "a0.95_k4")),
    # CA-1: przy k = 1 M_pop ≈ 0 przy każdym α; przy k = 4 M_pop > 0 przy α ≤ 0,95.
    *(P("CA-1", "M_pop", "0", ("C", f"a{a}_k1")) for a in ("0.85", "0.95", "2")),
    *(P("CA-1", "M_pop", "+", ("C", f"a{a}_k4")) for a in ("0.85", "0.95")),
    # C_ruch: koszt 0,25 prawie bez zmian; koszt 0,5 – mniej ruchu i mniej żywych niż A/k1_R2.
    P("C_ruch", "udzial_ruchu", "0", ("C_ruch", "ruch0.25"), ("A", "k1_R2")),
    P("C_ruch", "udzial_ruchu", "-", ("C_ruch", "ruch0.5"), ("A", "k1_R2")),
    P("C_ruch", "zywi_srednia", "-", ("C_ruch", "ruch0.5"), ("A", "k1_R2")),
)

# Przewidywania o liczbie ziaren: (id, (seria, wariant), miara, najmniej, najwięcej).
PRZEWIDYWANIA_LICZBOWE = (
    ("B2", ("B", "p1_R2"), "n_K_D_utrwalone", 5, 13),
    ("C1", ("C", "a0.85_k1"), "n_wymarlych", 0, 0),
    ("C1", ("C", "a0.85_k4"), "n_wymarlych", 0, 0),
)


def ocen(
    srednia: float, dol: float, gora: float, zgodne: int, kierunek: str,
    min_zgodnych: int, prog: float = 0.0, pomijalnosc: bool = True,
) -> tuple[str, str]:
    """Zwraca (ocena, uwaga) według sekcji 6 planu; dla poziomu próg zastępuje zero."""
    if np.isnan(srednia):
        return "brak danych", ""
    if kierunek == "+" and dol > prog and zgodne >= min_zgodnych:
        return "potwierdzone", ""
    if kierunek == "-" and gora < prog and zgodne >= min_zgodnych:
        return "potwierdzone", ""
    uwaga = ""
    if (kierunek == "+" and gora < prog) or (kierunek == "-" and dol > prog):
        uwaga = "przedział po przeciwnej stronie"
    if pomijalnosc and -PROG_POMIJALNOSCI <= dol and gora <= PROG_POMIJALNOSCI:
        return "pomijalne", uwaga
    return "niejednoznaczne", uwaga


def _wynik_poziomu(miary: pd.DataFrame, p: Przewidywanie) -> dict:
    seria, wariant = p.wariant
    wybor = miary["seria"].eq(seria) & miary["wariant"].eq(wariant)
    wartosci = miary.loc[wybor, p.miara].dropna().to_numpy(dtype=float)
    if not len(wartosci):
        return {"srednia": np.nan, "pu95_dol": np.nan, "pu95_gora": np.nan, "n": 0, "zgodne": 0}
    klucz = "|".join(("poziom", seria, wariant, p.miara))
    dol, gora = wstepne.przedzial_bootstrap(wartosci, klucz)
    zgodne = (wartosci > p.prog).sum() if p.kierunek == "+" else (wartosci < p.prog).sum()
    return {"srednia": wartosci.mean(), "pu95_dol": dol, "pu95_gora": gora,
            "n": len(wartosci), "zgodne": int(zgodne)}


def _wynik_roznicy(pary: pd.DataFrame, p: Przewidywanie) -> dict:
    klucz = (*p.wariant, *p.odniesienie, p.miara)
    indeks = pary.set_index(["seria", "wariant", "seria_odniesienia", "odniesienie", "miara"])
    if klucz not in indeks.index:
        raise KeyError(f"{p.id}: brak porównania {klucz} w POROWNANIA")
    wiersz = indeks.loc[klucz]
    zgodne = wiersz["dodatnie"] if p.kierunek == "+" else wiersz["ujemne"]
    return {"srednia": wiersz["roznica"], "pu95_dol": wiersz["pu95_dol"],
            "pu95_gora": wiersz["pu95_gora"], "n": int(wiersz["pary"]), "zgodne": int(zgodne)}


def ocen_przewidywania(
    miary: pd.DataFrame, pary: pd.DataFrame, przewidywania: tuple[Przewidywanie, ...],
    min_zgodnych: int,
) -> pd.DataFrame:
    """Jeden wiersz na przewidywanie: wynik, 95% PU, liczba zgodnych ziaren i ocena."""
    rekordy = []
    for p in przewidywania:
        roznica = p.odniesienie is not None
        wynik = _wynik_roznicy(pary, p) if roznica else _wynik_poziomu(miary, p)
        pomijalnosc = p.miara in MIARY_UDZIALOW and (roznica or p.prog == 0)
        ocena, uwaga = ocen(wynik["srednia"], wynik["pu95_dol"], wynik["pu95_gora"],
                            wynik["zgodne"], p.kierunek, min_zgodnych, p.prog, pomijalnosc)
        oczekiwana = "pomijalne" if p.kierunek == "0" else "potwierdzone"
        rekordy.append({
            "id": p.id, "wariant": "/".join(p.wariant),
            "odniesienie": "/".join(p.odniesienie) if roznica else f"próg {p.prog:g}".replace(".", ","),
            "miara": p.miara, "kierunek": p.kierunek, **wynik,
            "ocena": ocena, "zgodne_z_przewidywaniem": ocena == oczekiwana, "uwaga": uwaga,
        })
    return pd.DataFrame(rekordy)


def liczby_ziaren(miary: pd.DataFrame) -> pd.DataFrame:
    """Na wariant: ile ziaren spełnia warunek i ile ma wynik (kolumny `_ocenione`).

    Wymarcie jest wynikiem: warunek niespełniony. Bez wyniku jest żywe ziarno, któremu brakuje miar.
    """
    wymarle = miary["wymarcie"].eq(1)
    liczby = miary[["seria", "wariant"]].assign(
        n_wymarlych=wymarle,
        n_wymarlych_ocenione=True,
        n_K_D_utrwalone=miary["K_D"].ge(wstepne.PROG_UTRWALENIA),
        n_K_D_utrwalone_ocenione=wymarle | miary["K_D"].notna(),
    )
    return liczby.groupby(["seria", "wariant"], sort=False).sum()


def ocen_liczbe(wartosc: int, ocenione: int, planowane: int, najmniej: int, najwiecej: int) -> str:
    """Ocenia liczbę ziaren; „nierozstrzygnięte”, gdy brakujące ziarna mogłyby zmienić ocenę."""
    if not ocenione:
        return "brak danych"
    najwyzej = wartosc + planowane - ocenione  # gdyby każde brakujące ziarno spełniło warunek
    if najmniej <= wartosc and najwyzej <= najwiecej:
        return "potwierdzone"
    if wartosc > najwiecej or najwyzej < najmniej:
        return "niepotwierdzone"
    return "nierozstrzygnięte"


def ocen_przewidywania_liczbowe(tabela: pd.DataFrame, planowane: int) -> pd.DataFrame:
    """Sprawdza przewidywania o liczbie ziaren; `tabela` z liczby_ziaren."""
    rekordy = []
    for id_, wariant, miara, najmniej, najwiecej in PRZEWIDYWANIA_LICZBOWE:
        wartosc, ocenione = 0, 0
        if wariant in tabela.index:
            wartosc, ocenione = (int(n) for n in tabela.loc[wariant, [miara, f"{miara}_ocenione"]])
        rekordy.append({
            "id": id_, "wariant": "/".join(wariant), "miara": miara, "wartosc": wartosc,
            "ocenione": ocenione, "planowane": planowane, "zakres": f"{najmniej}–{najwiecej}",
            "ocena": ocen_liczbe(wartosc, ocenione, planowane, najmniej, najwiecej),
        })
    return pd.DataFrame(rekordy)


def m_pop_w_czasie(katalog: Path, kontrole: pd.DataFrame, serie: tuple[str, ...]) -> pd.DataFrame:
    """M_pop = (S − K) / D w każdym pokoleniu zaliczonych przebiegów; pokolenie bez dylematów → NaN."""
    tabele = []
    zaliczone = kontrole.loc[kontrole["ok"] & kontrole["seria"].isin(serie)]
    for wiersz in zaliczone.itertuples():
        pokolenia = pd.read_csv(katalog / wiersz.seria / wiersz.id / "pokolenia.csv",
                                usecols=["pokolenie", "S", "K", "D"])
        m_pop = (pokolenia["S"] - pokolenia["K"]) / pokolenia["D"].where(pokolenia["D"] > 0)
        tabele.append(pd.DataFrame({
            "seria": wiersz.seria, "wariant": wiersz.wariant, "ziarno": wiersz.ziarno,
            "pokolenie": pokolenia["pokolenie"], "M_pop": m_pop,
        }))
    return pd.concat(tabele, ignore_index=True)


def wykres_m_pop(przebiegi: pd.DataFrame, seria: str, plik: Path) -> None:
    """CA-1: panel na wariant, cienkie linie ziaren i gruba średnia po żyjących ziarnach."""
    dane = przebiegi.loc[przebiegi["seria"].eq(seria)]
    warianty = list(dict.fromkeys(dane["wariant"]))
    kolumny = KOLUMNY_WYKRESU_CA1[seria]
    wiersze = math.ceil(len(warianty) / kolumny)
    fig, osie = plt.subplots(wiersze, kolumny, sharex=True, sharey=True, squeeze=False,
                             figsize=(2.5 * kolumny, 2.3 * wiersze), layout="constrained")
    for os, wariant in zip(osie.flat, warianty):
        przebiegi_wariantu = dane.loc[dane["wariant"].eq(wariant)]
        for _, ziarno in przebiegi_wariantu.groupby("ziarno"):
            os.plot(ziarno["pokolenie"], ziarno["M_pop"], color="0.78", linewidth=0.5)
        srednia = przebiegi_wariantu.groupby("pokolenie")["M_pop"].mean()
        os.plot(srednia.index, srednia, color="#233B50", linewidth=1.6)
        os.axhline(0, color="0.5", linewidth=0.8)
        os.set_title(wariant.replace("_", " "), fontsize=9)
    for os in osie.flat[len(warianty):]:
        os.set_visible(False)
    fig.supxlabel("Pokolenie")
    fig.supylabel("$M_{pop}$")
    fig.savefig(plik)
    plt.close(fig)


def _materialy(podsumowanie: pd.DataFrame, pary: pd.DataFrame, oceny: pd.DataFrame,
               wyjscie: Path) -> None:
    for seria, miary in MIARY_WYKRESOW.items():
        srednie = podsumowanie.loc[podsumowanie["seria"].eq(seria)].copy()
        srednie["n_wymarlych"] = srednie["n_ziaren"] - srednie["n_bez_wymarcia"]
        wstepne.zapisz_tex(
            wyjscie / f"{seria}_srednie.tex",
            srednie[["wariant", "S_D", "K_D", "M_pop", "zywi_srednia", "n_wymarlych"]],
            ("Wariant", "$S/D$", "$K/D$", "$M_{pop}$", "Żywi (okno)", "Wymarcia"),
            "lrrrrr",
        )
        pary_serii = pary.loc[
            pary["eksperyment"].eq(seria) & pary["miara"].isin([nazwa for nazwa, _ in miary])
        ].copy()
        pary_serii["kontrast"] = pary_serii["wariant"] + " $-$ " + pary_serii["odniesienie"]
        wstepne.zapisz_tex(
            wyjscie / f"{seria}_roznice.tex",
            pary_serii[["kontrast", "miara", "roznica", "pu95_dol", "pu95_gora", "pary", "dodatnie", "ujemne"]],
            ("Porównanie", "Miara", r"$\Delta$", "Dolny", "Górny", "Pary", "+", "$-$"),
            "llrrrrrr",
        )
        wstepne.wykres_efektow(pary_serii, miary, wyjscie / f"{seria}_efekty.pdf")
    wstepne.zapisz_tex(
        wyjscie / "przewidywania.tex",
        oceny[["id", "wariant", "odniesienie", "miara", "kierunek", "srednia", "pu95_dol",
               "pu95_gora", "zgodne", "n", "ocena"]],
        ("Id", "Wariant", "Odniesienie", "Miara", "Kier.", "Wynik", "Dolny", "Górny", "Zgodne", "n", "Ocena"),
        "lllllrrrrrl",
    )


def analizuj(katalog: Path, wyjscie: Path, katalog_serii: Path = KATALOG_SERII,
             okno: int = OKNO) -> pd.DataFrame:
    """Tworzy wszystkie tabele, wykresy i pliki CSV; zwraca kontrolę jakości przebiegów."""
    wyjscie.mkdir(parents=True, exist_ok=True)
    definicje = {seria: wczytaj_serie(katalog_serii / f"{seria}.toml") for seria in SERIE}
    ziarna = set(definicje["A"].ziarna)
    if any(set(definicja.ziarna) != ziarna for definicja in definicje.values()):
        raise ValueError("Serie docelowe muszą mieć te same ziarna (plan, sekcja 5)")
    limity = {seria: int(d.stale["przebieg.pokolenia"]) for seria, d in definicje.items()}

    miary, kontrole, metadane = wstepne.wczytaj_miary(katalog, katalog_serii, limity, ziarna, okno)
    kontrole.to_csv(wyjscie / "kontrola_jakosci.csv", index=False)
    podsumowanie = wstepne.podsumuj_warianty(miary)
    pary = wstepne.porownaj_pary(miary, POROWNANIA)
    oceny = ocen_przewidywania(miary, pary, PRZEWIDYWANIA, math.ceil(UDZIAL_ZGODNYCH * len(ziarna)))
    liczbowe = ocen_przewidywania_liczbowe(liczby_ziaren(miary), len(ziarna))
    przebiegi = m_pop_w_czasie(katalog, kontrole, tuple(KOLUMNY_WYKRESU_CA1))

    miary.to_csv(wyjscie / "miary_ziaren.csv", index=False)
    podsumowanie.to_csv(wyjscie / "srednie_wariantow.csv", index=False)
    pary.to_csv(wyjscie / "roznice_par.csv", index=False)
    oceny.to_csv(wyjscie / "przewidywania.csv", index=False)
    liczbowe.to_csv(wyjscie / "przewidywania_liczbowe.csv", index=False)
    (przebiegi.groupby(["seria", "wariant", "pokolenie"], sort=False)["M_pop"]
     .agg(srednia="mean", ziarna="count").reset_index()
     .to_csv(wyjscie / "CA1_M_pop_w_czasie.csv", index=False))
    (wyjscie / "metadane.json").write_text(
        json.dumps(metadane, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _materialy(podsumowanie, pary, oceny, wyjscie)
    for seria in KOLUMNY_WYKRESU_CA1:
        wykres_m_pop(przebiegi, seria, wyjscie / f"CA1_{seria}_M_pop.pdf")
    return kontrole


def main(argv: list[str] | None = None) -> int:
    for strumien in (sys.stdout, sys.stderr):
        ustaw_kodowanie = getattr(strumien, "reconfigure", None)
        if ustaw_kodowanie is not None:
            ustaw_kodowanie(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Analiza serii docelowych A, B, C i C_ruch (CA-1, CA-4).")
    parser.add_argument("katalog", nargs="?", type=Path, default=Path("wyniki/KM4"))
    parser.add_argument("--wyjscie", type=Path, default=Path("wyniki/analiza/KM4-docelowe"))
    parser.add_argument("--katalog-serii", type=Path, default=KATALOG_SERII,
                        help="katalog z definicjami serii (inny tylko dla danych próbnych)")
    parser.add_argument("--okno", type=int, default=OKNO)
    args = parser.parse_args(argv)
    try:
        kontrole = analizuj(args.katalog, args.wyjscie, args.katalog_serii, args.okno)
    except (OSError, ValueError, KeyError) as blad:
        print(f"Błąd analizy serii docelowych: {blad}", file=sys.stderr)
        return 2
    niezaliczone = kontrole.loc[~kontrole["ok"], "id"].tolist()
    if niezaliczone:
        # Plan, sekcja 9: przebiegi niezaliczone wyłączamy i wymieniamy w dokumencie.
        print(f"Wyłączone po kontroli jakości ({len(niezaliczone)}): {', '.join(niezaliczone)}",
              file=sys.stderr)
    print(f"Materiały zapisano w {args.wyjscie}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
