"""Sprawdza konfiguracje E2–E4 i porównanie rezultatów pilotażu KM4."""

import json
from pathlib import Path

import pandas as pd
import pytest

from analiza.zgodnosc_pilotazu import main
from moralnosc import seria


KATALOG_REPO = Path(__file__).resolve().parents[1]


def test_referencyjna_km4_zmienia_tylko_ustalone_parametry():
    oczekiwana = seria.wczytaj_konfiguracje(KATALOG_REPO / "konfiguracje/referencyjna.toml")
    oczekiwana["ewolucja"].update(selekcja="top", q=0.3)
    oczekiwana["obserwacje"].update(skala_pol=5.0, skala_agentow=50.0)
    oczekiwana["siec"]["tau"] = 0.5
    oczekiwana["koszty"]["k_dar"] = 1.0
    oczekiwana["zapis"]["katalog"] = "wyniki/referencyjna_km4"

    km4 = seria.wczytaj_konfiguracje(KATALOG_REPO / "konfiguracje/referencyjna_km4.toml")
    assert km4 == oczekiwana


@pytest.mark.parametrize(
    "nazwa,pokolenia,warianty",
    [
        ("E2", 40, {
            (2.0, 50.0, 0.5, 1.0, 2, "prog"), (2.0, 50.0, 0.5, 1.0, 2, "top"),
            (2.0, 5.0, 0.5, 1.0, 2, "top"), (0.5, 5.0, 0.5, 1.0, 2, "top"),
        }),
        ("E3", 80, {
            (0.5, 5.0, 0.0, 1.0, 2, "top"), (0.5, 5.0, 0.5, 1.0, 2, "top"),
            (0.5, 5.0, 1.0, 1.0, 2, "top"), (2.0, 5.0, 0.0, 1.0, 2, "top"),
            (2.0, 5.0, 1.0, 1.0, 2, "top"),
        }),
        ("E4", 80, {
            (0.5, 5.0, 0.5, 1.0, 2, "top"), (0.5, 5.0, 0.5, 2.0, 2, "top"),
            (0.5, 5.0, 0.5, 4.0, 2, "top"), (0.5, 5.0, 0.5, 8.0, 2, "top"),
            (0.5, 5.0, 0.5, 1.0, 63, "top"), (0.5, 5.0, 0.5, 8.0, 63, "top"),
            (2.0, 5.0, 0.5, 8.0, 2, "top"),
        }),
    ],
)
def test_plan_pilotazu_km4(nazwa, pokolenia, warianty):
    definicja = seria.wczytaj_serie(KATALOG_REPO / f"konfiguracje/km4/{nazwa}.toml")
    bazowa = seria.wczytaj_baze(KATALOG_REPO / definicja.bazowa)
    plany = seria.rozwin_serie(definicja)
    assert len(plany) == 16 * len(warianty)

    rzeczywiste = set()
    for plan in plany:
        if plan.wariant.zmiany.get("koszty.p") == 0.0:
            with pytest.warns(UserWarning, match="niedodatni oczekiwany zysk"):
                cfg = seria.zbuduj_konfiguracje(definicja, plan, bazowa)
        else:
            cfg = seria.zbuduj_konfiguracje(definicja, plan, bazowa)
        assert cfg["przebieg"]["pokolenia"] == pokolenia
        assert cfg["zapis"]["dylematy"] is False
        assert cfg["ewolucja"]["q"] == 0.3
        assert cfg["obserwacje"]["skala_agentow"] == 50.0
        rzeczywiste.add((
            cfg["siec"]["tau"], cfg["obserwacje"]["skala_pol"], cfg["koszty"]["p"],
            cfg["koszty"]["k_dar"], cfg["ewolucja"]["R"], cfg["ewolucja"]["selekcja"],
            cfg["przebieg"]["ziarno"],
        ))

    assert rzeczywiste == {(*wariant, ziarno) for wariant in warianty for ziarno in range(901, 917)}


def test_warianty_wrazliwosci_km4():
    definicja = seria.wczytaj_serie(KATALOG_REPO / "konfiguracje/km4/wrazliwosc.toml")
    bazowa = seria.wczytaj_baze(KATALOG_REPO / definicja.bazowa)
    plany = seria.rozwin_serie(definicja)
    oczekiwane = {
        "tau1": (1.0, 0.4, 1.0, 0.5, "top", 5.0, 50.0),
        "k8_tau1": (1.0, 0.4, 8.0, 0.5, "top", 5.0, 50.0),
        "p1_tau1": (1.0, 0.4, 1.0, 1.0, "top", 5.0, 50.0),
        "sigma02": (0.5, 0.2, 1.0, 0.5, "top", 5.0, 50.0),
        "bez_top": (0.5, 0.4, 1.0, 0.5, "prog", 5.0, 50.0),
        "bez_skal": (0.5, 0.4, 1.0, 0.5, "top", 50.0, 50.0),
        "tau2": (2.0, 0.4, 1.0, 0.5, "top", 5.0, 50.0),
    }
    assert len(plany) == 112
    assert set(definicja.ziarna) == set(range(901, 917))
    for plan in plany:
        cfg = seria.zbuduj_konfiguracje(definicja, plan, bazowa)
        assert cfg["przebieg"]["pokolenia"] == 80
        assert cfg["zapis"]["dylematy"] is False
        assert (
            cfg["siec"]["tau"], cfg["ewolucja"]["sigma"], cfg["koszty"]["k_dar"], cfg["koszty"]["p"],
            cfg["ewolucja"]["selekcja"], cfg["obserwacje"]["skala_pol"], cfg["obserwacje"]["skala_agentow"],
        ) == oczekiwane[plan.wariant.nazwa]


@pytest.mark.parametrize(
    "zmiana,kod,opis",
    [
        ("tolerancja", 0, "OK (1 pokoleń)"),
        ("licznik", 1, "K: rozbieżność w pokoleniu 0"),
        ("roznorodnosc", 1, "roznorodnosc: rozbieżność w pokoleniu 0"),
        ("brak", 1, "niezgodna lista pokoleń"),
        ("brak_ziarna", 1, "niezgodna lista pokoleń"),
        ("duplikat", 2, "powtórzone pokolenie"),
        ("tau1", 0, "OK (1 pokoleń)"),
        ("sigma02", 0, "OK (1 pokoleń)"),
        ("dodatkowy_wariant", 0, "brak w archiwum – pominięto"),
        ("brak_wspolnych", 2, "brak wspólnych wariantów"),
    ],
)
def test_porownanie_pilotazu(tmp_path, capsys, zmiana, kod, opis):
    katalog = tmp_path / "E2_top30_skale_z901"
    katalog.mkdir()
    wariant = zmiana if zmiana in {"tau1", "sigma02"} else "top30_skale"
    statusy = [{
        "id": katalog.name, "wariant": wariant, "ziarno": 901,
        "status": "zakonczony", "katalog": str(katalog),
    }]
    if zmiana == "dodatkowy_wariant":
        statusy.append({**statusy[0], "id": "E2_km3_z901", "wariant": "km3"})
    pd.DataFrame(statusy).to_csv(tmp_path / "status.csv", index=False)
    (katalog / "konfiguracja.json").write_text(
        json.dumps({"konfiguracja": {"przebieg": {"pokolenia": 1}}}), encoding="utf-8"
    )
    dane = {"pokolenie": 0, "zywi_koniec": 15, "zakwalifikowani": 15,
            "S": 2, "K": 5, "D": 16, "roznorodnosc": 0.5}
    pd.DataFrame([dane]).to_csv(katalog / "pokolenia.csv", index=False)

    nazwa_archiwalna = {
        "tau1": "pelny-tau1", "sigma02": "pelny-sigma0.2", "brak_wspolnych": "obcy",
    }.get(zmiana, "top30+skale")
    stary = {**dane, "wariant": nazwa_archiwalna, "ziarno": 901}
    stary["zywi"] = stary.pop("zywi_koniec")
    stary["rodzice"] = stary.pop("zakwalifikowani")
    stary["rho"] = stary.pop("roznorodnosc") + 1e-14
    if zmiana == "licznik":
        stary["K"] += 1
    elif zmiana == "roznorodnosc":
        stary["rho"] += 1e-6
    elif zmiana == "brak":
        stary["pokolenie"] = 1
    elif zmiana == "brak_ziarna":
        stary["ziarno"] = 902
    archiwum = tmp_path / "E2.csv"
    wiersze = [stary, {**stary, "pokolenie": 2}]
    if zmiana == "duplikat":
        wiersze.append(stary)
    pd.DataFrame(wiersze).to_csv(archiwum, index=False)

    assert main([str(tmp_path), str(archiwum)]) == kod
    komunikaty = capsys.readouterr()
    assert opis in komunikaty.out + komunikaty.err
    if zmiana == "dodatkowy_wariant":
        assert "OK (1 pokoleń)" in komunikaty.out
