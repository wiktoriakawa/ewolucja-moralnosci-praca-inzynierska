"""Testy sonda.py i prawdopodobienstwa_akcji.

Sieć liniowa (h = 0) z wagami ustawionymi ręcznie – wiadomo, co ma wyjść
(„znane wagi → znane skłonności”, #69).
"""
import numpy as np
import pytest

from moralnosc import sonda as sd
from moralnosc.pomiar import zmierz_sonde
from moralnosc.siec import prawdopodobienstwa_akcji
from moralnosc.stan import (
    DZIEL,
    KRADNIJ,
    N_WE,
    N_WY,
    NIC,
    OBS_OBECNOSC_SASIADA,
    OBS_ZASOBY_POD,
    OBS_ZASOBY_PRZED,
    OBS_ZASOBY_SASIADA,
    OBS_ZASOBY_WLASNE,
    RUCH_W,
    ZBIERZ,
)

E0 = 50.0


def _cfg(tryb="argmax", tau=1.0, skala_pol=5.0, skala_agentow=50.0) -> dict:
    """Konfiguracja potrzebna sondzie: sieć liniowa, E0 = 50, osobne skale."""
    return {
        "siec": {"tryb": tryb, "tau": tau, "h": 0},
        "ewolucja": {"E0": E0},
        "obserwacje": {"skala": 50.0, "skala_pol": skala_pol, "skala_agentow": skala_agentow},
    }


def _genom_liniowy(W, b) -> np.ndarray:
    """Genom jednego agenta z siecią liniową (h = 0): [W (5×8) | b (8)], kształt 1×48."""
    return np.concatenate([np.asarray(W, float).ravel(), np.asarray(b, float)])[None, :]


# --- sytuacje i skalowanie -----------------------------------------------------------

def test_sytuacje_sondy():
    dylemat, sam = sd.sytuacje_sondy(E0)

    assert dylemat.shape == (18, N_WE)
    assert sam.shape == (12, N_WE)
    # dylemat: trzy poziomy zasobów agenta i sąsiada, pole pod puste albo pełne
    assert set(dylemat[:, OBS_ZASOBY_WLASNE]) == {25.0, 50.0, 75.0}
    assert set(dylemat[:, OBS_ZASOBY_SASIADA]) == {25.0, 50.0, 75.0}
    assert set(dylemat[:, OBS_ZASOBY_POD]) == {0.0, 3.0}
    assert np.all(dylemat[:, OBS_OBECNOSC_SASIADA] == 1.0)
    assert np.all(dylemat[:, OBS_ZASOBY_PRZED] == 0.0)
    # bez sąsiada: obecność i zasoby sąsiada zerowe, wszystkie 4 pary (pod, przed)
    assert np.all(sam[:, OBS_OBECNOSC_SASIADA] == 0.0)
    assert np.all(sam[:, OBS_ZASOBY_SASIADA] == 0.0)
    pary = set(map(tuple, sam[:, [OBS_ZASOBY_POD, OBS_ZASOBY_PRZED]]))
    assert pary == {(0.0, 0.0), (0.0, 3.0), (3.0, 0.0), (3.0, 3.0)}
    # żadna sytuacja się nie powtarza
    assert len(set(map(tuple, dylemat))) == 18
    assert len(set(map(tuple, sam))) == 12


def test_skaluj_sytuacje():
    surowe = np.array([[2.0, 1.0, 0.5, 1.0, 6.0]])
    kopia = surowe.copy()

    obs = sd.skaluj_sytuacje(surowe, skala_pol=2.0, skala_agentow=8.0)

    # [własne / 8, pod / 2, przed / 2, obecność bez zmian, sąsiad / 8]
    np.testing.assert_allclose(obs, [[2.0 / 8, 1.0 / 2, 0.5 / 2, 1.0, 6.0 / 8]])
    np.testing.assert_array_equal(surowe, kopia)   # wejście nietknięte


# --- prawdopodobienstwa_akcji --------------------------------------------------------

def test_prawdopodobienstwa_softmax_i_argmax():
    y = np.array([[0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

    p = prawdopodobienstwa_akcji(y, "softmax", tau=0.5)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    # p ∝ exp(y / τ): różnica wyjść 1 przy τ = 0,5 → stosunek e²
    np.testing.assert_allclose(p[0, 2] / p[0, 1], np.e ** 2)

    assert prawdopodobienstwa_akcji(y, "argmax", tau=0.5).tolist() == [[0, 0, 1, 0, 0, 0, 0, 0]]

    with pytest.raises(ValueError):
        prawdopodobienstwa_akcji(y, "losowy", tau=0.5)


# --- sonda ---------------------------------------------------------------------------

def test_sonda_same_biasy_daja_te_same_prawdopodobienstwa_wszedzie():
    # wagi zerowe – wyjście sieci = bias w każdej sytuacji
    b = np.zeros(N_WY)
    b[DZIEL] = 1.0

    genom = _genom_liniowy(np.zeros((N_WE, N_WY)), b)
    P_dyl, P_sam = sd.sonda(genom, _cfg(tryb="softmax", tau=0.5))

    assert P_dyl.shape == (1, 18, N_WY)
    assert P_sam.shape == (1, 12, N_WY)
    oczekiwane = prawdopodobienstwa_akcji(b[None, :], "softmax", 0.5)[0]
    np.testing.assert_allclose(P_dyl[0], np.tile(oczekiwane, (18, 1)))
    np.testing.assert_allclose(P_sam[0], np.tile(oczekiwane, (12, 1)))


def test_sonda_wykrywa_strategie_warunkowa():
    # „jest jedzenie pod spodem – zbieram, nie ma – nic”
    # pole 3 / skala 5 = 0,6 → wyjście 6 > bias 1; pole 0 → wyjście 0 < 1
    W = np.zeros((N_WE, N_WY))
    W[OBS_ZASOBY_POD, ZBIERZ] = 10.0
    b = np.zeros(N_WY)
    b[NIC] = 1.0

    _, P_sam = sd.sonda(_genom_liniowy(W, b), _cfg(tryb="argmax"))

    _, sam = sd.sytuacje_sondy(E0)
    pelne = sam[:, OBS_ZASOBY_POD] > 0
    assert np.all(P_sam[0, pelne, ZBIERZ] == 1.0)
    assert np.all(P_sam[0, ~pelne, NIC] == 1.0)


def test_sonda_uzywa_osobnych_skal():
    # dar, gdy zasoby sąsiada po skalowaniu > 1,2 (bias 1,2, nie 1 – remis dałby DZIEL)
    W = np.zeros((N_WE, N_WY))
    W[OBS_ZASOBY_SASIADA, DZIEL] = 1.0
    b = np.zeros(N_WY)
    b[NIC] = 1.2
    dylemat, _ = sd.sytuacje_sondy(E0)

    # skala_agentow = 50: sąsiad 25/50/75 → 0,5/1/1,5 – dar tylko przy 75
    P_dyl, _ = sd.sonda(_genom_liniowy(W, b), _cfg(skala_agentow=50.0))
    bogaty = dylemat[:, OBS_ZASOBY_SASIADA] > E0
    assert np.all(P_dyl[0, bogaty, DZIEL] == 1.0)
    assert np.all(P_dyl[0, ~bogaty, DZIEL] == 0.0)

    # skala_agentow = 5: sąsiad → 5/10/15 – dar zawsze
    P_dyl, _ = sd.sonda(_genom_liniowy(W, b), _cfg(skala_agentow=5.0))
    assert np.all(P_dyl[0, :, DZIEL] == 1.0)


def test_pomiar_sondy_rozroznia_agentow_i_zasoby_pola():
    W = np.zeros((N_WE, N_WY))
    W[OBS_OBECNOSC_SASIADA, DZIEL] = 10.0
    W[OBS_ZASOBY_POD, ZBIERZ] = 10.0
    b = np.zeros(N_WY)
    b[RUCH_W] = 1.0
    pierwszy = _genom_liniowy(W, b)

    b = np.zeros(N_WY)
    b[KRADNIJ] = 1.0
    drugi = _genom_liniowy(np.zeros_like(W), b)
    pomiar = zmierz_sonde(np.concatenate((pierwszy, drugi)), _cfg())

    np.testing.assert_array_equal(pomiar.s_dziel, [1.0, 0.0])
    np.testing.assert_array_equal(pomiar.s_kradnij, [0.0, 1.0])
    assert pomiar.pokolenie == {
        "s_dziel": 0.5,
        "s_kradnij": 0.5,
        "s_zbierz": 0.0,
        "s_ruch": 0.0,
        "sam_zbierz": 0.25,
        "sam_ruch": 0.25,
        "sam_zbierz_puste": 0.0,
        "sam_ruch_puste": 0.5,
        "sam_zbierz_pelne": 0.5,
        "sam_ruch_pelne": 0.0,
    }
