"""Definicje serii docelowych A–D dają konfiguracje zgodne z planem eksperymentów (#75, #98)."""

from pathlib import Path

import pytest

from moralnosc import seria
from moralnosc.konfiguracja import wczytaj_konfiguracje
from moralnosc.siec import dlugosc_genomu
from moralnosc.stan import N_WE, N_WY


KATALOG_REPO = Path(__file__).resolve().parents[1]
KATALOG_SERII = KATALOG_REPO / "konfiguracje" / "eksperymenty"
ZIARNA_DOCELOWE = set(range(1001, 1021))

# Seria B ma p = 0, więc walidacja słusznie ostrzega o nieopłacalnej kradzieży (plan, sekcja 4).
pytestmark = pytest.mark.filterwarnings("ignore:koszty.p, koszty.x, koszty.c_k")


def _konfiguracje(nazwa: str) -> list[tuple[seria.PlanPrzebiegu, dict]]:
    """Wszystkie przebiegi serii z pliku `<nazwa>.toml` razem z gotową konfiguracją."""
    definicja = seria.wczytaj_serie(KATALOG_SERII / f"{nazwa}.toml")
    bazowa = seria.wczytaj_baze(KATALOG_REPO / definicja.bazowa)
    return [
        (plan, seria.zbuduj_konfiguracje(definicja, plan, bazowa))
        for plan in seria.rozwin_serie(definicja)
    ]


@pytest.mark.parametrize(
    "nazwa,przebiegi,pokolenia",
    [
        ("A", 240, 200),
        ("B", 200, 200),
        ("C", 120, 200),
        ("C_ruch", 40, 200),
        ("C0_alfa", 40, 25),
        ("D", 160, 200),
    ],
)
def test_seria_docelowa_ma_liczbe_przebiegow_i_pokolen_z_planu(nazwa, przebiegi, pokolenia):
    konfiguracje = _konfiguracje(nazwa)

    assert len(konfiguracje) == przebiegi
    for _, cfg in konfiguracje:
        assert cfg["przebieg"]["pokolenia"] == pokolenia
        assert cfg["zapis"]["dylematy"] is False


@pytest.mark.parametrize("nazwa", ["A", "B", "C", "C_ruch", "D"])
def test_serie_docelowe_uzywaja_tych_samych_20_ziaren(nazwa):
    # Porównania w parach wymagają tych samych ziaren w każdym wariancie (plan, sekcja 5).
    assert {plan.ziarno for plan, _ in _konfiguracje(nazwa)} == ZIARNA_DOCELOWE


def test_seria_d_ma_r_rowne_3_przez_L_dla_kazdego_h():
    konfiguracje = _konfiguracje("D")

    assert {(cfg["siec"]["h"], cfg["koszty"]["k_dar"]) for _, cfg in konfiguracje} == {
        (h, k) for h in (0, 4, 8, 16) for k in (1.0, 8.0)
    }
    for _, cfg in konfiguracje:
        L = dlugosc_genomu(N_WE, N_WY, cfg["siec"]["h"])
        assert cfg["ewolucja"]["r"] == pytest.approx(3 / L)


def _bez_katalogu(cfg: dict) -> dict:
    return {sekcja: {k: v for k, v in pola.items() if k != "katalog"} for sekcja, pola in cfg.items()}


def test_seria_d_zmienia_tylko_h_r_i_k_wzgledem_konfiguracji_referencyjnej():
    referencyjna = wczytaj_konfiguracje(KATALOG_REPO / "konfiguracje" / "referencyjna_km4.toml")
    # Przebieg (ziarno, liczba pokoleń) i zapis ustawia seria, więc ich nie porównujemy.
    pomijane = {"przebieg", "zapis"}
    dozwolone = {("siec", "h"), ("ewolucja", "r"), ("koszty", "k_dar")}
    for plan, cfg in _konfiguracje("D"):
        rozne = {
            (sekcja, pole)
            for sekcja, pola in cfg.items() if sekcja not in pomijane
            for pole, wartosc in pola.items()
            if wartosc != referencyjna[sekcja][pole]
        }
        assert rozne <= dozwolone, plan.wariant.nazwa


@pytest.mark.parametrize("wariant_d,wariant_a", [("h8", "k1_R2"), ("h8_k8", "k8_R2")])
def test_seria_d_przy_h8_powtarza_konfiguracje_serii_a(wariant_d, wariant_a):
    # Ta sama konfiguracja i te same ziarna, więc w #99 pliki CSV muszą wyjść identyczne.
    d = {plan.ziarno: cfg for plan, cfg in _konfiguracje("D") if plan.wariant.nazwa == wariant_d}
    a = {plan.ziarno: cfg for plan, cfg in _konfiguracje("A") if plan.wariant.nazwa == wariant_a}
    assert d.keys() == a.keys()
    for ziarno in d:
        assert _bez_katalogu(d[ziarno]) == _bez_katalogu(a[ziarno])
