"""Kontrola i analiza eksperymentów wstępnych KM4."""

import argparse
from collections.abc import Callable
from hashlib import sha256
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analiza.jakosc import sprawdz_przebieg, wczytaj_przebieg
from moralnosc.pomiar import KOLUMNY_SONDY_POKOLENIA, PRZYCZYNA_KONIEC_POKOLENIA
from moralnosc.seria import rozwin_serie, wczytaj_serie
from moralnosc.stan import LICZBA_AKCJI, RUCH_E, RUCH_N, RUCH_S, RUCH_W, ZBIERZ


KATALOG_KONFIGURACJI = Path(__file__).resolve().parents[1] / "konfiguracje" / "km4"
POKOLENIA = {"E2": 40, "E3": 80, "E4": 80, "wrazliwosc": 80}
OKNO = 10
ZIARNA = set(range(901, 917))
LICZBA_PROB_BOOTSTRAP = 10_000
PROG_UTRWALENIA = 0.2
AKCJE = tuple(f"akcja_{kod}" for kod in range(LICZBA_AKCJI))
MIARY_OKNA = (
    "S_D", "K_D", "M_pop", "D", "zasoby_zywych", "roznorodnosc",
    "udzial_ruchu", "udzial_zbierania", *AKCJE, *KOLUMNY_SONDY_POKOLENIA,
    "kontrast_zbierania", "kontrast_ruchu",
)

# Każdy kontrast zmienia jeden czynnik względem podanego odniesienia.
POROWNANIA = {
    "E2": (
        ("E2", "top30", "E2", "km3"),
        ("E2", "top30_skale", "E2", "top30"),
        ("E2", "top30_skale_tau05", "E2", "top30_skale"),
    ),
    "E3": (
        ("E3", "p0.5", "E3", "p0"),
        ("E3", "p1", "E3", "p0"),
        ("E3", "p1", "E3", "p0.5"),
        ("E3", "p1_tau2", "E3", "p0_tau2"),
        ("E3", "p0_tau2", "E3", "p0"),
        ("E3", "p1_tau2", "E3", "p1"),
    ),
    "E4": (
        ("E4", "k2_R2", "E4", "k1_R2"),
        ("E4", "k4_R2", "E4", "k1_R2"),
        ("E4", "k8_R2", "E4", "k1_R2"),
        ("E4", "k8_R63", "E4", "k1_R63"),
        ("E4", "k1_R63", "E4", "k1_R2"),
        ("E4", "k8_R63", "E4", "k8_R2"),
        ("E4", "k8_R2_tau2", "E4", "k8_R2"),
    ),
    "wrazliwosc": (
        ("wrazliwosc", "tau1", "E3", "p0.5"),
        ("wrazliwosc", "k8_tau1", "E4", "k8_R2"),
        ("wrazliwosc", "p1_tau1", "E3", "p1"),
        ("wrazliwosc", "sigma02", "E3", "p0.5"),
        ("E3", "p0.5", "wrazliwosc", "bez_top"),
        ("E3", "p0.5", "wrazliwosc", "bez_skal"),
        ("E3", "p0.5", "wrazliwosc", "tau2"),
    ),
}

MIARY_WYKRESOW = {
    "E2": (("kontrast_zbierania", "Sonda zbierania: pole pełne − puste"),
           ("udzial_rodzicow", "Udział zakwalifikowanych wśród żywych")),
    "E3": (("K_D", "Udział intencji kradzieży (K/D)"),
           ("zywi_koniec", "Liczba żywych na końcu")),
    "E4": (("S_D", "Udział intencji dzielenia (S/D)"),
           ("zasoby_zywych", "Średnie zasoby żywych")),
    "wrazliwosc": (("S_D", "Udział intencji dzielenia (S/D)"),
                   ("K_D", "Udział intencji kradzieży (K/D)")),
}
ETYKIETY_E2 = {
    "km3": "KM3", "top30": "Top 30%", "top30_skale": "Osobne skale",
    "top30_skale_tau05": "Temperatura 0,5",
}
KROTKIE_NAZWY = {
    "kontrast_zbierania": "Kontrast sondy", "udzial_rodzicow": "Udział rodziców",
    "K_D": "K/D", "S_D": "S/D", "zywi_koniec": "Żywi (koniec)",
    "zasoby_zywych": "Zasoby żywych",
}


def miary_przebiegu(
    pokolenia: pd.DataFrame, agenci: pd.DataFrame, limit_pokolen: int, okno: int = OKNO
) -> dict[str, float]:
    """Liczy miary dla jednego ziarna w ostatnich `okno` planowanych pokoleniach."""
    planowane_okno = range(limit_pokolen - okno, limit_pokolen)
    pokolenia = pokolenia.set_index("pokolenie").sort_index()
    wymarcie = bool(pokolenia["zywi_koniec"].iloc[-1] == 0)
    # Po wymarciu w planowanych pokoleniach pozostaje zero żywych i rodziców.
    okno = pokolenia.loc[pokolenia.index.isin(planowane_okno)]
    zywi = okno["zywi_koniec"].reindex(planowane_okno, fill_value=0)
    rodzice = okno["zakwalifikowani"].reindex(planowane_okno, fill_value=0)
    miary = {
        "zywi_p0": pokolenia.loc[0, "zywi_koniec"],
        "zywi_koniec": zywi.iloc[-1],
        "zywi_srednia": zywi.mean(),
        "rodzice_srednia": rodzice.mean(),
        "udzial_rodzicow": rodzice.sum() / zywi.sum() if zywi.sum() else np.nan,
        "wymarcie": float(wymarcie),
    }
    if wymarcie:
        miary.update(dict.fromkeys(MIARY_OKNA, np.nan))
        return miary

    s, k, d = okno[["S", "K", "D"]].sum()
    zywi_agenci = agenci.loc[
        agenci["pokolenie"].isin(planowane_okno)
        & agenci["przyczyna_smierci"].eq(PRZYCZYNA_KONIEC_POKOLENIA)
    ]
    udzialy_akcji = okno[list(AKCJE)].sum()
    udzialy_akcji = udzialy_akcji / udzialy_akcji.sum()
    miary.update({
        "S_D": s / d if d else np.nan,
        "K_D": k / d if d else np.nan,
        "M_pop": (s - k) / d if d else np.nan,
        "D": d,
        "zasoby_zywych": zywi_agenci["zasoby_koniec"].mean(),
        "roznorodnosc": okno["roznorodnosc"].mean(),
        "udzial_ruchu": sum(udzialy_akcji[f"akcja_{kod}"] for kod in (RUCH_N, RUCH_E, RUCH_S, RUCH_W)),
        "udzial_zbierania": udzialy_akcji[f"akcja_{ZBIERZ}"],
        **udzialy_akcji.to_dict(),
        **okno[list(KOLUMNY_SONDY_POKOLENIA)].mean().to_dict(),
    })
    miary["kontrast_zbierania"] = miary["sam_zbierz_pelne"] - miary["sam_zbierz_puste"]
    miary["kontrast_ruchu"] = miary["sam_ruch_pelne"] - miary["sam_ruch_puste"]
    return miary


def wczytaj_miary(
    katalog: Path,
    katalog_konfiguracji: Path = KATALOG_KONFIGURACJI,
    limity: dict[str, int] = POKOLENIA,
    ziarna: set[int] = ZIARNA,
    okno: int = OKNO,
    dodatkowe_miary: Callable[[pd.DataFrame, pd.DataFrame, int, int], dict] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Wczytuje wszystkie planowane przebiegi i zwraca jedno podsumowanie na ziarno.

    `limity` to liczba pokoleń każdej serii; przebieg niezaliczony w kontroli jakości nie ma miar.
    `dodatkowe_miary(pokolenia, agenci, limit, okno)` dopisuje miary do wiersza ziarna.
    """
    miary, kontrole = [], []
    metadane = {}
    for seria, limit in limity.items():
        definicja = wczytaj_serie(katalog_konfiguracji / f"{seria}.toml")
        plany = rozwin_serie(definicja)
        folder = katalog / seria
        status = pd.read_csv(folder / "status.csv").set_index("id")
        if not status.index.is_unique or set(status.index) != {plan.identyfikator for plan in plany}:
            raise ValueError(f"{seria}: status.csv nie odpowiada pełnej definicji serii")
        if not status["status"].eq("zakonczony").all() or set(status["ziarno"]) != ziarna:
            raise ValueError(
                f"{seria}: potrzebne są zakończone przebiegi dla ziaren {min(ziarna)}–{max(ziarna)}"
            )

        metadane[seria] = {"okno": [limit - okno, limit - 1], "warianty": {}}
        for plan in plany:
            identyfikator = plan.identyfikator
            wariant = plan.wariant.nazwa
            wiersz = {"seria": seria, "wariant": wariant, "ziarno": plan.ziarno}
            dane = wczytaj_przebieg(folder / identyfikator)
            opis, pokolenia, agenci, dylematy = dane
            cfg = opis["konfiguracja"]
            przebieg = cfg["przebieg"]
            if przebieg["ziarno"] != plan.ziarno or przebieg["pokolenia"] != limit or dylematy is not None:
                raise ValueError(f"{identyfikator}: ziarno, liczba pokoleń lub zapis niezgodne z planem")
            for sciezka, wartosc in (definicja.stale | plan.wariant.zmiany).items():
                sekcja, pole = sciezka.split(".")
                if cfg[sekcja][pole] != wartosc:
                    raise ValueError(f"{identyfikator}: wartość {sciezka} niezgodna z planem")

            konfiguracja_wariantu = {
                **cfg, "przebieg": {k: v for k, v in przebieg.items() if k != "ziarno"},
                "zapis": {"dylematy": False},
            }
            wersja = opis["metadane"]["commit"]
            metadane_wariantu = metadane[seria]["warianty"].setdefault(
                wariant, {"konfiguracja": konfiguracja_wariantu, "ziarna_i_commity": {}}
            )
            if metadane_wariantu["konfiguracja"] != konfiguracja_wariantu:
                raise ValueError(f"{identyfikator}: konfiguracja zmienia się między ziarnami wariantu")
            metadane_wariantu["ziarna_i_commity"][plan.ziarno] = wersja

            bledy = [test["kontrola"] for test in sprawdz_przebieg(*dane) if not test["poprawna"]]
            kontrole.append({**wiersz, "id": identyfikator, "commit": wersja,
                             "czas_s": status.loc[identyfikator, "czas_s"], "ok": not bledy,
                             "bledy": ", ".join(bledy)})
            if not bledy:
                wiersz_miar = {**wiersz, **miary_przebiegu(pokolenia, agenci, limit, okno)}
                if dodatkowe_miary is not None:
                    wiersz_miar.update(dodatkowe_miary(pokolenia, agenci, limit, okno))
                miary.append(wiersz_miar)
        print(f"{seria}: sprawdzono {len(plany)} przebiegów", flush=True)
    return pd.DataFrame(miary), pd.DataFrame(kontrole), metadane


def przedzial_bootstrap(wartosci: np.ndarray, klucz: str) -> tuple[float, float]:
    """Percentylowy 95% PU średniej. Ziarno losowania wynika z klucza, nie z kolejności raportu."""
    ziarno_bootstrapu = int.from_bytes(sha256(klucz.encode("utf-8")).digest(), "big")
    rng = np.random.default_rng(ziarno_bootstrapu)
    probki = rng.choice(wartosci, size=(LICZBA_PROB_BOOTSTRAP, len(wartosci)), replace=True)
    dol, gora = np.percentile(probki.mean(axis=1), [2.5, 97.5])
    return dol, gora


def porownaj_pary(miary: pd.DataFrame, porownania: dict | None = None) -> pd.DataFrame:
    """Porównuje warianty na wspólnych ziarnach i liczy percentylowe 95% PU.

    `porownania`: {eksperyment: ((seria, wariant, seria_ref, odniesienie), ...)}; domyślnie KM4.
    Wariant bez żadnego zaliczonego przebiegu daje wiersze „brak danych” (0 par).
    """
    porownania = POROWNANIA if porownania is None else porownania
    po_wariancie = miary.set_index(["seria", "wariant", "ziarno"]).sort_index()
    if not po_wariancie.index.is_unique:
        raise ValueError("Powtórzona para wariant–ziarno w tej samej serii")
    bez_przebiegow = po_wariancie.iloc[:0].droplevel(["seria", "wariant"])
    rekordy = []
    for eksperyment, zestaw in porownania.items():
        for seria, wariant, seria_ref, odniesienie in zestaw:
            a, b = (
                po_wariancie.loc[klucz] if klucz in po_wariancie.index else bez_przebiegow
                for klucz in ((seria, wariant), (seria_ref, odniesienie))
            )
            roznice = a - b
            for nazwa in roznice:
                wartosci = roznice[nazwa].dropna().to_numpy(dtype=float)
                n = len(wartosci)
                dol, gora, srednia = np.nan, np.nan, np.nan
                if n:
                    klucz = "|".join((seria, wariant, seria_ref, odniesienie, nazwa))
                    dol, gora = przedzial_bootstrap(wartosci, klucz)
                    srednia = wartosci.mean()
                dodatnie = int((wartosci > 0).sum())
                ujemne = int((wartosci < 0).sum())
                if not n:
                    kierunek, zgodne = "brak danych", None
                elif srednia > 0:
                    kierunek, zgodne = "wzrost", dodatnie
                elif srednia < 0:
                    kierunek, zgodne = "spadek", ujemne
                else:
                    kierunek, zgodne = "zero", n - dodatnie - ujemne
                rekordy.append({
                    "eksperyment": eksperyment, "seria": seria, "wariant": wariant,
                    "seria_odniesienia": seria_ref, "odniesienie": odniesienie,
                    "miara": nazwa, "roznica": srednia, "pu95_dol": dol, "pu95_gora": gora,
                    "pary": n, "dodatnie": dodatnie, "ujemne": ujemne,
                    "bez_zmian": n - dodatnie - ujemne,
                    "kierunek_sredniej": kierunek, "zgodne_z_kierunkiem": zgodne,
                })
    return pd.DataFrame(rekordy)


def podsumuj_warianty(miary: pd.DataFrame) -> pd.DataFrame:
    grupy = miary.groupby(["seria", "wariant"], sort=False)
    srednie = grupy.mean(numeric_only=True).drop(columns=["ziarno", "wymarcie"])
    srednie["n_ziaren"] = grupy.size()
    srednie["n_bez_wymarcia"] = (grupy.size() - grupy["wymarcie"].sum()).astype(int)
    for nazwa in ("S_D", "K_D"):
        srednie[f"n_{nazwa}_obliczone"] = grupy[nazwa].count()
        srednie[f"n_{nazwa}_utrwalone"] = grupy[nazwa].agg(lambda x: x.ge(PROG_UTRWALENIA).sum())
    return srednie.reset_index()


def _wartosc_tex(wartosc: object) -> str:
    if pd.isna(wartosc):
        return "--"
    if isinstance(wartosc, float):
        return f"{wartosc:.3f}".replace(".", "{,}")
    return str(wartosc).replace("_", r"\_").replace("%", r"\%")


def zapisz_tex(plik: Path, tabela: pd.DataFrame, naglowki: tuple[str, ...], wyrownanie: str) -> None:
    wiersze = [" & ".join(naglowki) + r" \\"]
    for wartosci in tabela.itertuples(index=False, name=None):
        wiersze.append(" & ".join(_wartosc_tex(w) for w in wartosci) + r" \\")
    linie = [rf"\begin{{tabular}}{{{wyrownanie}}}", r"\toprule",
             wiersze[0], r"\midrule", *wiersze[1:], r"\bottomrule", r"\end{tabular}", ""]
    plik.write_text("\n".join(linie), encoding="utf-8")


def wykres_efektow(pary: pd.DataFrame, miary: tuple[tuple[str, str], ...], plik: Path) -> None:
    """Rysuje różnice w parach z 95% PU: panel na miarę, wiersz na kontrast (kolumna `kontrast`)."""
    liczba_kontrastow = pary["kontrast"].nunique()
    fig, osie = plt.subplots(
        1, len(miary), sharey=True, figsize=(5 * len(miary), max(4, 0.28 * liczba_kontrastow)),
        layout="constrained", squeeze=False,
    )
    for os, (nazwa, tytul) in zip(osie[0], miary, strict=True):
        dane = pary.loc[pary["miara"].eq(nazwa)]
        y = np.arange(len(dane))
        os.axvline(0, color="0.5", linewidth=1)
        os.hlines(y, dane["pu95_dol"], dane["pu95_gora"], color="#336B87", linewidth=2)
        os.plot(dane["roznica"], y, "o", color="#233B50")
        napisy = dane["kontrast"].str.replace(" $-$ ", " − ", regex=False)
        os.set_yticks(y, napisy.str.replace("_", " ", regex=False))
        os.set_title(tytul)
        os.set_xlabel("Różnica i 95% przedział bootstrap")
        if nazwa == "zasoby_zywych":
            os.set_xscale("symlog", linthresh=10)
            os.set_xlabel("Różnica i 95% przedział bootstrap (skala symlog)")
        os.grid(axis="y", alpha=0.15)
    osie[0][0].invert_yaxis()
    fig.savefig(plik)
    plt.close(fig)


def _materialy_serii(warianty: pd.DataFrame, pary: pd.DataFrame, katalog: Path) -> None:
    for seria, miary in MIARY_WYKRESOW.items():
        klucze = [nazwa for nazwa, _ in miary]
        podsumowanie = warianty.loc[warianty["seria"].eq(seria)]
        pary_serii = pary.loc[pary["eksperyment"].eq(seria) & pary["miara"].isin(klucze)].copy()
        etykiety = ETYKIETY_E2 if seria == "E2" else {}
        wariant = pary_serii["wariant"].replace(etykiety)
        odniesienie = pary_serii["odniesienie"].replace(etykiety)
        pary_serii["kontrast"] = wariant + " $-$ " + odniesienie
        tabela_par = pary_serii.assign(miara=pary_serii["miara"].replace(KROTKIE_NAZWY))
        zapisz_tex(
            katalog / f"{seria}_srednie.tex",
            podsumowanie.assign(wariant=podsumowanie["wariant"].replace(etykiety))[
                ["wariant", "S_D", "K_D", "M_pop", "zywi_p0", "zywi_koniec", "n_bez_wymarcia"]
            ],
            ("Wariant", "$S/D$", "$K/D$", "$M_{pop}$", "Żywi (0)", "Żywi (koniec)", "Bez wymarcia"),
            "lrrrrrr",
        )
        zapisz_tex(
            katalog / f"{seria}_roznice.tex",
            tabela_par[["kontrast", "miara", "roznica", "pu95_dol", "pu95_gora", "pary", "dodatnie", "ujemne"]],
            ("Porównanie", "Miara", r"$\Delta$", "Dolny", "Górny", "Pary", "+", "$-$"),
            "llrrrrrr",
        )
        wykres_efektow(pary_serii, miary, katalog / f"{seria}_efekty.pdf")

    e2 = warianty.loc[warianty["seria"].eq("E2")]
    fig, os = plt.subplots(figsize=(7, 3.8), layout="constrained")
    x = np.arange(len(e2))
    os.plot(x, e2["sam_zbierz_puste"], "o-", label="Pole puste", color="#233B50")
    os.plot(x, e2["sam_zbierz_pelne"], "s--", label="Pole pełne", color="#A05C43")
    os.set_xticks(x, e2["wariant"].replace(ETYKIETY_E2))
    os.set_ylim(0, 1)
    os.set_ylabel("Skłonność do zbierania")
    os.grid(axis="y", alpha=0.15)
    os.legend()
    fig.savefig(katalog / "E2_sonda.pdf")
    plt.close(fig)

    e3 = warianty.loc[warianty["seria"].eq("E3")]
    zapisz_tex(
        katalog / "E3_utrwalona_kradziez.tex",
        e3[["wariant", "n_K_D_utrwalone", "n_K_D_obliczone"]],
        ("Wariant", r"Ziarna z $K/D \geq 0{,}2$", "Ziarna z obliczonym $K/D$"),
        "lrr",
    )


def analizuj(katalog: Path, wyjscie: Path) -> bool:
    wyjscie.mkdir(parents=True, exist_ok=True)
    miary, kontrole, metadane = wczytaj_miary(katalog)
    kontrole.to_csv(wyjscie / "kontrola_jakosci.csv", index=False)
    if not kontrole["ok"].all():
        return False
    podsumowanie = podsumuj_warianty(miary)
    pary = porownaj_pary(miary)
    miary.to_csv(wyjscie / "miary_ziaren.csv", index=False)
    podsumowanie.to_csv(wyjscie / "srednie_wariantow.csv", index=False)
    pary.to_csv(wyjscie / "roznice_par.csv", index=False)
    (wyjscie / "metadane.json").write_text(
        json.dumps(metadane, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _materialy_serii(podsumowanie, pary, wyjscie)
    return True


def main(argv: list[str] | None = None) -> int:
    for strumien in (sys.stdout, sys.stderr):
        ustaw_kodowanie = getattr(strumien, "reconfigure", None)
        if ustaw_kodowanie is not None:
            ustaw_kodowanie(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Wygeneruj wyniki eksperymentów wstępnych KM4.")
    parser.add_argument("katalog", nargs="?", type=Path, default=Path("wyniki/KM4"))
    parser.add_argument("--wyjscie", type=Path, default=Path("wyniki/analiza/KM4-wstepne"))
    args = parser.parse_args(argv)
    try:
        poprawne = analizuj(args.katalog, args.wyjscie)
    except (OSError, ValueError, KeyError) as blad:
        print(f"Błąd analizy KM4: {blad}", file=sys.stderr)
        return 2
    if not poprawne:
        print("Kontrola jakości wykryła błędy. Sprawdź kontrola_jakosci.csv.", file=sys.stderr)
        return 1
    print(f"Materiały zapisano w {args.wyjscie}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
