"""Testy ewolucja.py."""
import copy

import numpy as np
import pytest

from moralnosc import ewolucja
from moralnosc.stan import POLNOC, PUSTE, pusty_stan
from pomocnicze import sprawdz_niezmienniki

H, W, N, L = 3, 4, 4, 48
T = 3.0                   # próg kwalifikacji


@pytest.fixture
def stan():
    """Koniec pokolenia, plansza 3×4, ids 10–40:

            kol 0   kol 1   kol 2   kol 3
      w 0   [A0]     .       .      [A1]      A0: 5.0 (≥ T)     A1: 2.0 (< T)
      w 1    .       .       .       .
      w 2   [A2]     .       .       .        A2: 3.0 (= T)     A3: martwy, 9.0

    Genom agenta i to same wartości i – widać, czyj genom dostał potomek.
    """
    s = pusty_stan(H=H, W=W, N=N, L=L)
    s.pojemnosc = np.full((H, W), 4.0)
    s.zasoby_pol = np.full((H, W), 1.0)
    s.pozycje[:] = [[0, 0], [0, 3], [2, 0], [2, 3]]
    s.kierunki[:] = POLNOC
    s.zywy[:] = [True, True, True, False]
    for i in (0, 1, 2):  # martwy A3 poza mapą
        s.zajetosc[s.pozycje[i, 0], s.pozycje[i, 1]] = i
    s.zasoby_agentow[:] = [5.0, 2.0, 3.0, 9.0]
    s.ids[:] = [10, 20, 30, 40]  # celowo różne od indeksów
    s.nastepny_id = 41
    s.genomy[:] = np.arange(N)[:, None]
    sprawdz_niezmienniki(s)
    return s


@pytest.fixture
def cfg():
    return {"ewolucja": {"r": "auto", "sigma": 0.2, "w_max": 5.0, "R": 1, "E0": 10.0}}


# --- mutuj ---------------------------------------------------------------------------

def test_mutuj_przy_r_zero_kopiuje_genom():
    rng = np.random.default_rng(0)
    rodzice = rng.uniform(-1.0, 1.0, size=(3, L))   # w [−w_max, w_max] – bez przycięcia
    kopia = rodzice.copy()

    potomkowie = ewolucja.mutuj(rodzice, r=0.0, sigma=0.5, w_max=5.0, rng=rng)

    np.testing.assert_array_equal(potomkowie, rodzice)
    assert not np.shares_memory(potomkowie, rodzice)    # nowa tablica
    np.testing.assert_array_equal(rodzice, kopia)       # wejście nietknięte


def test_mutuj_przy_duzym_sigma_wagi_w_zakresie():
    rng = np.random.default_rng(2)
    rodzice = rng.uniform(-4.0, 4.0, size=(50, L))
    kopia = rodzice.copy()

    # r = 1 i σ = 100: prawie każda waga wypadłaby poza [−4, 4] bez przycięcia
    potomkowie = ewolucja.mutuj(rodzice, r=1.0, sigma=100.0, w_max=4.0, rng=rng)

    assert np.all(np.abs(potomkowie) <= 4.0)
    assert np.mean(np.abs(potomkowie) == 4.0) > 0.9   # przycięcie naprawdę zadziałało
    np.testing.assert_array_equal(rodzice, kopia)


# --- kwalifikacja --------------------------------------------------------------------

def test_kwalifikacja_prog_wlacznie_i_bez_martwych(stan):
    maska, awaryjny = ewolucja.kwalifikacja(stan, T)

    # A2 ma dokładnie T – tak; martwy A3 – nie, mimo najwięcej zasobów
    assert maska.tolist() == [True, False, True, False]
    assert awaryjny is False


def test_kwalifikacja_awaryjna_gdy_nikt_nie_osiaga_progu(stan):
    maska, awaryjny = ewolucja.kwalifikacja(stan, 6.0)

    # wszyscy żywi, ale nie martwy A3
    assert maska.tolist() == [True, True, True, False]
    assert awaryjny is True
    assert not np.shares_memory(maska, stan.zywy)


# --- kwalifikacja_top ----------------------------------------------------------------

def test_top_rodzicami_najbogatsi_zywi(stan):
    # q = 0,5 → n = 2 → granica = 2. największa wśród żywych (5, 3, 2) = 3
    maska, awaryjny = ewolucja.kwalifikacja_top(stan, q=0.5)

    # A0 i A2 – tak; martwy A3 – nie, mimo najwięcej zasobów
    assert maska.tolist() == [True, False, True, False]
    assert awaryjny is False


def test_top_remis_na_granicy_wchodza_wszyscy(stan):
    stan.zasoby_agentow[2] = 5.0   # A2 ma tyle co A0

    maska, _ = ewolucja.kwalifikacja_top(stan, q=0.25)   # n = 1, granica 5.0

    # rodziców jest 2, czyli więcej niż n
    assert maska.tolist() == [True, False, True, False]


def test_top_n_liczone_od_N_a_nie_od_zywych(stan):
    # n = round(0,75 · 4) = 3 (od 3 żywych byłoby round(2,25) = 2); żywych 3 ≤ n
    maska, awaryjny = ewolucja.kwalifikacja_top(stan, q=0.75)

    assert maska.tolist() == [True, True, True, False]
    assert awaryjny is False
    assert not np.shares_memory(maska, stan.zywy)


def test_top_co_najmniej_jeden_rodzic(stan):
    # round(0,01 · 4) = 0, ale n = max(1, 0) = 1
    maska, _ = ewolucja.kwalifikacja_top(stan, q=0.01)

    assert maska.tolist() == [True, False, False, False]


def test_top_60_rodzicow_przy_q_03_i_N_200():
    s = pusty_stan(H=20, W=20, N=200, L=L)
    s.zywy[:] = True
    # różne zasoby 0…199 w losowej kolejności – bez remisów
    s.zasoby_agentow[:] = np.random.default_rng(0).permutation(200).astype(float)

    maska, _ = ewolucja.kwalifikacja_top(s, q=0.3)

    assert maska.sum() == 60
    # najbiedniejszy rodzic bogatszy od najbogatszego nie-rodzica
    assert s.zasoby_agentow[maska].min() > s.zasoby_agentow[~maska].max()


@pytest.mark.parametrize(
    ("ew", "oczekiwana"),
    [
        ({"selekcja": "prog", "T": T}, [True, False, True, False]),
        # brak klucza = "prog"
        ({"T": T}, [True, False, True, False]),
        # "top" – T ignorowane
        ({"selekcja": "top", "q": 0.25, "T": T}, [True, False, False, False]),
    ],
)
def test_kwalifikacja_wg_reguly(stan, ew, oczekiwana):
    maska, _ = ewolucja.kwalifikacja_wg_reguly(stan, ew)

    assert maska.tolist() == oczekiwana


# --- nowe_pokolenie ------------------------------------------------------------------

def test_nowe_pokolenie_rodzice_tylko_z_zakwalifikowanych(stan, cfg):
    cfg["ewolucja"]["r"] = 0.0   # genom potomka = genom rodzica
    maska, _ = ewolucja.kwalifikacja(stan, T)  # tylko A0 i A2
    rng = np.random.default_rng(7)
    stare_ids = stan.ids.copy()

    rodzice = ewolucja.nowe_pokolenie(stan, maska, cfg, rng)

    assert rodzice.shape == (N,)
    assert set(rodzice.tolist()) <= {0, 2}

    assert stan.ids.tolist() == [41, 42, 43, 44]
    assert stan.nastepny_id == 45
    # rodzice – indeksy starego pokolenia; stan.rodzic – trwałe id
    np.testing.assert_array_equal(stan.rodzic, stare_ids[rodzice])
    assert stan.zywy.all()
    np.testing.assert_allclose(stan.zasoby_agentow, 10.0)
    assert stan.pokolenie == 1

    np.testing.assert_array_equal(stan.genomy, np.repeat(rodzice[:, None], L, axis=1))
    sprawdz_niezmienniki(stan)


def test_nowe_pokolenie_to_samo_ziarno_identyczne(stan, cfg):
    maska, _ = ewolucja.kwalifikacja(stan, T)
    a, b, c = copy.deepcopy(stan), copy.deepcopy(stan), copy.deepcopy(stan)

    rodzice_a = ewolucja.nowe_pokolenie(a, maska, cfg, np.random.default_rng(21))
    rodzice_b = ewolucja.nowe_pokolenie(b, maska, cfg, np.random.default_rng(21))
    ewolucja.nowe_pokolenie(c, maska, cfg, np.random.default_rng(22))

    # NF-03: ten sam stan i ziarno → identyczne nowe pokolenie
    np.testing.assert_array_equal(rodzice_a, rodzice_b)
    for pole in ("genomy", "pozycje", "zajetosc", "kierunki", "rodzic", "ids"):
        np.testing.assert_array_equal(getattr(a, pole), getattr(b, pole), err_msg=pole)
    # inne ziarno → inne genomy (mutacja) – test nie jest pusty
    assert not np.array_equal(a.genomy, c.genomy)


# --- rozmiesc_potomkow ---------------------------------------------------------------

def test_rozmiesc_potomkow_na_pelnej_planszy():
    # 12 potomków na 12 polach, rodzice w rogu – przy R = 1 promień musi rosnąć
    pozycje_rodzicow = np.zeros((H * W, 2), dtype=np.int64)
    rng = np.random.default_rng(1)

    pozycje, zajetosc = ewolucja.rozmiesc_potomkow(pozycje_rodzicow, 1, H, W, rng)

    assert sorted(zajetosc.ravel().tolist()) == list(range(H * W))
    np.testing.assert_array_equal(zajetosc[pozycje[:, 0], pozycje[:, 1]], np.arange(H * W))


def test_rozmiesc_potomkow_za_duzo_potomkow():
    # 13 potomków na 12 polach – błąd zamiast nieskończonego powiększania promienia
    with pytest.raises(ValueError, match="nie zmieści się"):
        ewolucja.rozmiesc_potomkow(
            np.zeros((H * W + 1, 2), dtype=np.int64), 1, H, W, np.random.default_rng(0)
        )


@pytest.mark.parametrize("ziarno", range(20))
def test_potomkowie_w_kwadracie_R_wokol_rodzica(ziarno):
    # plansza 10×10, 8 potomków – kwadrat (2R+1)² nigdy się nie zapełni, R nie rośnie
    H_, W_, R = 10, 10, 2
    rodzice = np.array([[0, 0], [0, 0], [9, 9], [5, 5], [5, 5], [5, 5], [0, 7], [9, 2]])

    pozycje, zajetosc = ewolucja.rozmiesc_potomkow(rodzice, R, H_, W_, np.random.default_rng(ziarno))

    # w kwadracie o promieniu R wokół rodzica (Chebyszew) i na planszy (przycięcie przy brzegu)
    assert np.all(np.abs(pozycje - rodzice).max(axis=1) <= R)
    assert np.all((pozycje >= 0) & (pozycje < [H_, W_]))
    # bez kolizji, mapa zajętości zgodna z pozycjami
    assert len({tuple(p) for p in pozycje}) == len(rodzice)
    np.testing.assert_array_equal(zajetosc[pozycje[:, 0], pozycje[:, 1]], np.arange(len(rodzice)))
    assert np.count_nonzero(zajetosc != PUSTE) == len(rodzice)


# --- roznorodnosc --------------------------------------------------------------------

def test_roznorodnosc_policzona_recznie():
    # pary: 5, 0, 5 → średnia 10/3
    genomy = np.array([[0.0, 0.0], [3.0, 4.0], [0.0, 0.0]])

    wynik = ewolucja.roznorodnosc(genomy)

    assert wynik == pytest.approx(10 / 3)
    assert isinstance(wynik, float)
    np.testing.assert_array_equal(genomy, [[0.0, 0.0], [3.0, 4.0], [0.0, 0.0]])  # wejście nietknięte


def test_roznorodnosc_klonow_i_jednego_agenta():
    assert ewolucja.roznorodnosc(np.ones((5, 7))) == 0.0
    # klony o „nieokrągłych” wagach: bez clip mogłoby wyjść nan
    klony = np.tile(np.random.default_rng(3).standard_normal(48), (6, 1))
    wynik = ewolucja.roznorodnosc(klony)
    assert np.isfinite(wynik) and wynik == pytest.approx(0.0, abs=1e-6)
    # brak par
    assert ewolucja.roznorodnosc(np.ones((1, 7))) == 0.0
    assert ewolucja.roznorodnosc(np.ones((0, 7))) == 0.0


def test_roznorodnosc_zgodna_z_wersja_wprost():
    genomy = np.random.default_rng(0).standard_normal((20, 36))
    # wprost: tablica 20×20×36 różnic
    odleglosci = np.linalg.norm(genomy[:, None, :] - genomy[None, :, :], axis=2)
    i, j = np.triu_indices(20, k=1)

    assert ewolucja.roznorodnosc(genomy) == pytest.approx(odleglosci[i, j].mean())


def test_roznorodnosc_nie_zalezy_od_kolejnosci_agentow():
    rng = np.random.default_rng(1)
    genomy = rng.standard_normal((10, 48))
    permutacja = rng.permutation(10)

    assert ewolucja.roznorodnosc(genomy[permutacja]) == pytest.approx(ewolucja.roznorodnosc(genomy))


# --- pokolenie_zerowe ----------------------------------------------------------------

def test_pokolenie_zerowe_spelnia_niezmienniki():
    cfg = {
        "plansza": {"H": H, "W": W},
        "populacja": {"N": 5},
        "zasoby": {"c_min": 1.0, "c_max": 4.0},
        "ewolucja": {"E0": 10.0},
        "siec": {"h": 0},
    }

    s = ewolucja.pokolenie_zerowe(cfg, np.random.default_rng(0))

    assert s.genomy.shape == (5, L)
    assert np.any(s.genomy != 0)  # wylosowane, nie zera z pusty_stan
    assert s.zywy.all()
    np.testing.assert_allclose(s.zasoby_agentow, 10.0)
    assert s.ids.tolist() == [0, 1, 2, 3, 4]
    assert np.all(s.rodzic == PUSTE)
    assert (s.nastepny_id, s.pokolenie) == (5, 0)
    np.testing.assert_array_equal(s.zasoby_pol, s.pojemnosc)  # pola pełne
    sprawdz_niezmienniki(s)


def test_pokolenie_zerowe_z_warstwa_ukryta_ma_dluzszy_genom():
    cfg = {
        "plansza": {"H": H, "W": W},
        "populacja": {"N": 5},
        "zasoby": {"c_min": 1.0, "c_max": 4.0},
        "ewolucja": {"E0": 10.0},
        "siec": {"h": 8},
    }

    s = ewolucja.pokolenie_zerowe(cfg, np.random.default_rng(0))

    assert s.genomy.shape == (5, 120)   # 6·8 + 9·8
    assert np.any(s.genomy != 0)
    sprawdz_niezmienniki(s)
    # plansza losowana przed genomami – nie zależy od h
    s_lin = ewolucja.pokolenie_zerowe({**cfg, "siec": {"h": 0}}, np.random.default_rng(0))
    np.testing.assert_array_equal(s.pojemnosc, s_lin.pojemnosc)
