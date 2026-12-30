"""Seria D: sieci o różnej liczbie neuronów ukrytych h (plan_eksperymentow.md, sekcje 4, 7 i 12; #77)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analiza import eksperymenty_wstepne as wstepne
from moralnosc.ewolucja import pokolenie_zerowe
from moralnosc.pomiar import PRZYCZYNA_KONIEC_POKOLENIA
from moralnosc.seria import DefinicjaSerii, rozwin_serie, wczytaj_baze, zbuduj_konfiguracje
from moralnosc.siec import dlugosc_genomu
from moralnosc.sonda import sonda
from moralnosc.stan import N_WE, N_WY


SERIA = "D"
WARTOSCI_H = (0, 4, 8, 16)
H_ODNIESIENIA = 8
# Wariant − odniesienie: h = 8 przy tym samym k; k = 1 przy tym samym h (plan, sekcja 4).
POROWNANIA = (
    *((SERIA, f"h{h}{k}", SERIA, f"h{H_ODNIESIENIA}{k}") for k in ("", "_k8") for h in (0, 4, 16)),
    *((SERIA, f"h{h}_k8", SERIA, f"h{h}") for h in WARTOSCI_H),
)
# Tempo adaptacji: zasoby na końcu 40-pokoleniowego pilotażu, z którego pochodzi przewidywanie planu.
POKOLENIA_WCZESNE = range(30, 40)
SONDA_P0 = ("s_dziel", "s_kradnij", "sam_zbierz_puste", "sam_zbierz_pelne")
KOLORY_H = {0: "#84b9f3", 4: "#519ced", 8: "#2370cd", 16: "#0f4a96"}


def wczytaj_pokolenia(katalog: Path, kontrole: pd.DataFrame) -> pd.DataFrame:
    """Zaliczone przebiegi serii D: żywi, ich średnie zasoby i sonda w każdym pokoleniu."""
    tabele = []
    for wiersz in kontrole.loc[kontrole["ok"] & kontrole["seria"].eq(SERIA)].itertuples():
        folder = katalog / SERIA / wiersz.id
        pokolenia = pd.read_csv(folder / "pokolenia.csv", usecols=["pokolenie", "zywi_koniec", *SONDA_P0])
        agenci = pd.read_csv(folder / "agenci.csv", usecols=["pokolenie", "przyczyna_smierci", "zasoby_koniec"])
        zywi = agenci.loc[agenci["przyczyna_smierci"].eq(PRZYCZYNA_KONIEC_POKOLENIA)]
        pokolenia["zasoby_zywych"] = pokolenia["pokolenie"].map(zywi.groupby("pokolenie")["zasoby_koniec"].mean())
        tabele.append(pokolenia.assign(wariant=wiersz.wariant, ziarno=wiersz.ziarno))
    return pd.concat(tabele, ignore_index=True)


def miary_sieci(miary: pd.DataFrame, pokolenia: pd.DataFrame, kontrole: pd.DataFrame) -> pd.DataFrame:
    """Na przebieg serii D: zasoby w pokoleniach 30–39 (brak po wymarciu) i czas na pokolenie."""
    klucz = ["wariant", "ziarno"]
    czasy = kontrole.loc[kontrole["seria"].eq(SERIA)].set_index(klucz)["czas_s"]
    liczba_pokolen = pokolenia.groupby(klucz).size()
    wczesne = pokolenia.loc[pokolenia["pokolenie"].isin(POKOLENIA_WCZESNE)].groupby(klucz)["zasoby_zywych"].mean()
    wynik = miary.loc[miary["seria"].eq(SERIA), ["seria", *klucz, "wymarcie"]].set_index(klucz)
    wynik["zasoby_30_39"] = wczesne.reindex(wynik.index).where(wynik["wymarcie"].eq(0))
    wynik["czas_pokolenia_s"] = czasy.reindex(wynik.index) / liczba_pokolen.reindex(wynik.index)
    return wynik.drop(columns="wymarcie").reset_index()[["seria", *klucz, "zasoby_30_39", "czas_pokolenia_s"]]


def pewnosc_pokolenia_0(definicja: DefinicjaSerii) -> pd.DataFrame:
    """Średnie prawdopodobieństwo najbardziej prawdopodobnej akcji w 30 sytuacjach sondy.

    Odtwarza genomy pokolenia 0 z konfiguracji i ziarna. Bliżej 1 = mniej losowe decyzje;
    pokazuje zakłócenie z sekcji 12 planu (większa sieć od startu decyduje mniej losowo).
    """
    bazowa = wczytaj_baze(definicja.bazowa)
    rekordy = []
    for plan in rozwin_serie(definicja):
        cfg = zbuduj_konfiguracje(definicja, plan, bazowa)
        stan = pokolenie_zerowe(cfg, np.random.default_rng(plan.ziarno))
        najwieksze = np.concatenate([P.max(axis=2) for P in sonda(stan.genomy, cfg)], axis=1)
        rekordy.append({"wariant": plan.wariant.nazwa, "h": cfg["siec"]["h"], "ziarno": plan.ziarno,
                        "pewnosc_p0": najwieksze.mean()})
    return pd.DataFrame(rekordy)


def podsumuj(podsumowanie: pd.DataFrame, sieci: pd.DataFrame, pokolenia: pd.DataFrame,
             pewnosc: pd.DataFrame) -> pd.DataFrame:
    """Jeden wiersz na wariant D: okno, pokolenia 30–39, czas i pokolenie 0."""
    tabela = podsumowanie.loc[podsumowanie["seria"].eq(SERIA)].set_index("wariant")[
        ["zasoby_zywych", "zywi_srednia", "S_D", "K_D", "n_S_D_utrwalone", "n_K_D_utrwalone",
         "n_ziaren", "n_bez_wymarcia", "s_dziel", "s_kradnij", "kontrast_zbierania", "zywi_p0"]
    ]
    srednie = sieci.groupby("wariant")[["zasoby_30_39", "czas_pokolenia_s"]].mean()
    p0 = pokolenia.loc[pokolenia["pokolenie"].eq(0)].groupby("wariant")[list(SONDA_P0)].mean()
    p0["kontrast_zbierania"] = p0["sam_zbierz_pelne"] - p0["sam_zbierz_puste"]
    p0 = p0[["s_dziel", "s_kradnij", "kontrast_zbierania"]].add_suffix("_p0")
    tabela = tabela.join([srednie, p0, pewnosc.groupby("wariant")[["h", "pewnosc_p0"]].mean()])
    tabela["h"] = tabela["h"].astype(int)
    tabela.insert(0, "L", [dlugosc_genomu(N_WE, N_WY, h) for h in tabela["h"]])
    return tabela.reset_index()


def _podpisz_linie(os: plt.Axes, konce: dict[int, float]) -> None:
    """Podpisy h przy końcach linii, rozsunięte symetrycznie, gdy linie kończą się blisko siebie."""
    odstep = 0.07 * (os.get_ylim()[1] - os.get_ylim()[0])
    pary = sorted(konce.items(), key=lambda para: para[1])
    miejsca = []
    for _, y in pary:
        miejsca.append(max(y, miejsca[-1] + odstep) if miejsca else y)
    przesuniecie = np.mean(miejsca) - np.mean([y for _, y in pary])
    for (h, _), y in zip(pary, miejsca, strict=True):
        os.annotate(f"h = {h}", (1.01, y - przesuniecie), xycoords=("axes fraction", "data"),
                    va="center", fontsize=8, color="0.25")


def wykres_w_czasie(pokolenia: pd.DataFrame, limit: int, plik: Path) -> None:
    """Średnie po ziarnach: żywi (po wymarciu 0) i zasoby żywych; kolumna na k, linia na h."""
    fig, osie = plt.subplots(2, 2, sharex=True, figsize=(8, 5.6), layout="constrained")
    for kolumna, (dopisek, k) in enumerate((("", 1), ("_k8", 8))):
        for os, miara in zip(osie[:, kolumna], ("zywi_koniec", "zasoby_zywych"), strict=True):
            konce = {}
            for h in WARTOSCI_H:
                dane = pokolenia.loc[pokolenia["wariant"].eq(f"h{h}{dopisek}")].pivot(
                    index="pokolenie", columns="ziarno", values=miara).reindex(range(limit))
                srednia = (dane.fillna(0) if miara == "zywi_koniec" else dane).mean(axis=1)
                os.plot(srednia.index, srednia, color=KOLORY_H[h], linewidth=1.6)
                if srednia.notna().any():  # wariant bez zaliczonych przebiegów nie ma linii
                    konce[h] = srednia.dropna().iloc[-1]
            os.set_ylim(0, 1.08 * os.get_ylim()[1])
            _podpisz_linie(os, konce)
            os.grid(axis="y", color="0.9", linewidth=0.8)
            os.spines[["top", "right"]].set_visible(False)
        osie[0, kolumna].set_title(f"k = {k}", fontsize=10)
        osie[1, kolumna].set_xlabel("Pokolenie")
    osie[0, 1].sharey(osie[0, 0])  # zasoby mają różne skale: przy k = 8 dar tworzy zasoby
    osie[0, 0].set_ylabel("Średnia liczba żywych")
    osie[1, 0].set_ylabel("Średnie zasoby żywych")
    fig.savefig(plik)
    plt.close(fig)


def zapisz(katalog: Path, definicja: DefinicjaSerii, limit: int, miary: pd.DataFrame,
           kontrole: pd.DataFrame, podsumowanie: pd.DataFrame, wyjscie: Path) -> None:
    """Tworzy tabele i wykres serii D; porównania i oceny są we wspólnych plikach serii docelowych."""
    pokolenia = wczytaj_pokolenia(katalog, kontrole)
    sieci = miary_sieci(miary, pokolenia, kontrole)
    tabela = podsumuj(podsumowanie, sieci, pokolenia, pewnosc_pokolenia_0(definicja))
    sieci.to_csv(wyjscie / "D_sieci_ziarna.csv", index=False)
    wstepne.porownaj_pary(sieci, {SERIA: POROWNANIA}).to_csv(wyjscie / "D_sieci_roznice.csv", index=False)
    tabela.to_csv(wyjscie / "D_sieci.csv", index=False)
    wstepne.zapisz_tex(
        wyjscie / "D_sieci.tex",
        tabela[["wariant", "L", "zasoby_zywych", "zywi_srednia", "S_D", "K_D", "n_S_D_utrwalone",
                "zasoby_30_39", "czas_pokolenia_s"]],
        ("Wariant", "$L$", "Zasoby", "Żywi", "$S/D$", "$K/D$", "Utrwalone dzielenie",
         "Zasoby (30--39)", "Czas [s]"),
        "lrrrrrrrr",
    )
    wstepne.zapisz_tex(
        wyjscie / "D_sonda.tex",
        tabela[["wariant", "zywi_p0", "pewnosc_p0", "s_dziel_p0", "s_dziel", "s_kradnij_p0",
                "s_kradnij", "kontrast_zbierania_p0", "kontrast_zbierania"]],
        ("Wariant", "Żywi (0)", "Pewność (0)", "Dziel (0)", "Dziel", "Kradnij (0)", "Kradnij",
         "Kontrast (0)", "Kontrast"),
        "lrrrrrrrr",
    )
    wykres_w_czasie(pokolenia, limit, wyjscie / "D_w_czasie.pdf")
