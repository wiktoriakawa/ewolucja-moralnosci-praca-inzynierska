"""Sonda sieci: skłonności agentów w standardowych sytuacjach (#69).

Własne zasoby agenta i zasoby sąsiada ∈ {0,5; 1; 1,5}·E0, zasoby pól ∈ {0; 3}.
Dylemat (18): własne zasoby × zasoby sąsiada × pole pod agentem; pole przed puste, sąsiad obecny.
Bez sąsiada (12): własne zasoby × pole pod × pole przed.
Główną miarą pracy zostaje M – sonda jest miarą uzupełniającą.
"""
import numpy as np
from numpy.typing import NDArray

from moralnosc.populacja import skale_wejsc
from moralnosc.siec import prawdopodobienstwa_akcji, wyjscia
from moralnosc.stan import (
    N_WY,
    OBS_ZASOBY_POD,
    OBS_ZASOBY_PRZED,
    OBS_ZASOBY_SASIADA,
    OBS_ZASOBY_WLASNE,
)

POLE_PUSTE = 0.0
POLE_PELNE = 3.0   # zasób pola w sytuacjach sondy (pilotaż)


def sytuacje_sondy(E0: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Surowe obserwacje sondy: (dylemat 18×5, bez sąsiada 12×5), kolumny jak OBS_*."""
    poziomy = (0.5 * E0, E0, 1.5 * E0)
    pola = (POLE_PUSTE, POLE_PELNE)
    # krotka = (własne, pod, przed, obecność, sąsiad); kolejność pętli jak w pilotażu
    dylemat = [(w, pod, 0.0, 1.0, s) for w in poziomy for s in poziomy for pod in pola]
    sam = [(w, pod, przed, 0.0, 0.0) for w in poziomy for pod in pola for przed in pola]
    return np.array(dylemat), np.array(sam)


def skaluj_sytuacje(
    surowe: NDArray[np.float64], skala_pol: float, skala_agentow: float
) -> NDArray[np.float64]:
    """Wejścia sieci z surowych sytuacji – te same skale co populacja.obserwacje."""
    obs = surowe.copy()   # bez kopii zmienilibyśmy tablicę sytuacji
    obs[:, [OBS_ZASOBY_POD, OBS_ZASOBY_PRZED]] /= skala_pol
    obs[:, [OBS_ZASOBY_WLASNE, OBS_ZASOBY_SASIADA]] /= skala_agentow
    return obs


def sonda(
    genomy: NDArray[np.float64], cfg: dict
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """(P_dylemat N×18×8, P_sam N×12×8): prawdopodobieństwa akcji agentów w sytuacjach.

    Bez losowania; skale, tryb, tau i h z konfiguracji – jak w przebiegu.
    """
    siec = cfg["siec"]
    skale = skale_wejsc(cfg["obserwacje"])
    N = genomy.shape[0]
    wyniki = []
    for surowe in sytuacje_sondy(cfg["ewolucja"]["E0"]):
        obs = skaluj_sytuacje(surowe, *skale)
        P = np.empty((N, obs.shape[0], N_WY))
        for k, wiersz in enumerate(obs):
            # ta sama sytuacja dla wszystkich agentów naraz
            y = wyjscia(np.tile(wiersz, (N, 1)), genomy, siec["h"])
            P[:, k] = prawdopodobienstwa_akcji(y, siec["tryb"], siec["tau"])
        wyniki.append(P)
    return wyniki[0], wyniki[1]
