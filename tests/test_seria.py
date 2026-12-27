"""Testy definiowania i wykonywania serii przebiegów."""

import csv
import json
from pathlib import Path

import pytest

from moralnosc import seria
from moralnosc.konfiguracja import BladKonfiguracji
from moralnosc.populacja import skale_wejsc


KATALOG_REPO = Path(__file__).resolve().parents[1]


def _zapisz_bazowa(sciezka) -> None:
    """Zapisuje małą konfigurację bazową odpowiednią do szybkich testów."""
    sciezka.write_text(
        """
[przebieg]
ziarno = 1
pokolenia = 1
kroki = 1

[plansza]
H = 2
W = 2

[populacja]
N = 2

[zasoby]
c_min = 1.0
c_max = 2.0
alfa = 1.0

[obserwacje]
skala = 2.0

[koszty]
m = 0.1
ruch = 0.0
s = 1.0
c_k = 0.5
p = 1.0
x = 1.0

[siec]
tryb = "argmax"
tau = 1.0
h = 0

[ewolucja]
T = 0.0
E0 = 10.0
r = 0.0
sigma = 0.0
w_max = 4.0
R = 1

[zapis]
katalog = "wyniki/bazowa"
""".strip(),
        encoding="utf-8",
    )


def _zapisz_definicje(
    sciezka,
    bazowa,
    katalog,
    *,
    ziarna=(11, 12),
    warianty=("niska", "wysoka"),
    bez_dylematow=False,
) -> None:
    """Zapisuje niewielką definicję serii w formacie K1.toml."""
    tabele_wariantow = "\n\n".join(
        f"""[[warianty]]
nazwa = "{nazwa}"
"obserwacje.skala" = {wartosc}.0"""
        for nazwa, wartosc in zip(warianty, range(2, 2 + len(warianty)))
    )
    lista_ziaren = ", ".join(str(ziarno) for ziarno in ziarna)
    ustawienie_dylematow = '\n"zapis.dylematy" = false' if bez_dylematow else ""
    sciezka.write_text(
        f"""
[seria]
nazwa = "test"
bazowa = "{bazowa.as_posix()}"
katalog = "{katalog.as_posix()}"
ziarna = [{lista_ziaren}]

[stale]
"przebieg.pokolenia" = 2{ustawienie_dylematow}

{tabele_wariantow}
""".strip(),
        encoding="utf-8",
    )


def _wczytaj_statusy(sciezka):
    with sciezka.open(encoding="utf-8", newline="") as plik:
        return list(csv.DictReader(plik))


def test_wczytaj_i_rozwin_serie_tworzy_iloczyn_wariantow_i_ziaren(tmp_path):
    """Dwa warianty i dwa ziarna tworzą cztery jednoznaczne przebiegi."""
    bazowa = tmp_path / "bazowa.toml"
    definicja_toml = tmp_path / "seria.toml"
    katalog = tmp_path / "wyniki"
    _zapisz_bazowa(bazowa)
    _zapisz_definicje(definicja_toml, bazowa, katalog)

    definicja = seria.wczytaj_serie(definicja_toml)
    plany = seria.rozwin_serie(definicja)

    assert [plan.identyfikator for plan in plany] == [
        "test_niska_z11",
        "test_niska_z12",
        "test_wysoka_z11",
        "test_wysoka_z12",
    ]
    assert [plan.katalog for plan in plany] == [
        katalog / plan.identyfikator for plan in plany
    ]


def test_k1_tworzy_27_poprawnych_konfiguracji():
    """Repozytoryjna definicja K1 pozostaje zgodna ze schematem konfiguracji."""
    definicja = seria.wczytaj_serie(KATALOG_REPO / "konfiguracje/kalibracja/K1.toml")
    bazowa = seria.wczytaj_konfiguracje(KATALOG_REPO / definicja.bazowa)
    plany = seria.rozwin_serie(definicja)

    konfiguracje = [
        seria.zbuduj_konfiguracje(definicja, plan, bazowa) for plan in plany
    ]

    assert len(konfiguracje) == 27
    assert {cfg["siec"]["h"] for cfg in konfiguracje} == {8}
    assert {cfg["przebieg"]["ziarno"] for cfg in konfiguracje} == {401, 402, 403}


def test_k1_siec_uzywa_skali_z_wariantu():
    """Skale wejść sieci liczone po nałożeniu wariantu: skala 5/10/50 → (5, 5)/(10, 10)/(50, 50)."""
    definicja = seria.wczytaj_serie(KATALOG_REPO / "konfiguracje/kalibracja/K1.toml")
    bazowa = seria.wczytaj_baze(KATALOG_REPO / definicja.bazowa)

    # skale_wejsc – tę parę dostaje populacja.obserwacje w petla.krok
    uzyte = {
        (cfg["obserwacje"]["skala"], skale_wejsc(cfg["obserwacje"]))
        for cfg in (
            seria.zbuduj_konfiguracje(definicja, plan, bazowa)
            for plan in seria.rozwin_serie(definicja)
        )
    }

    assert uzyte == {(s, (s, s)) for s in (5.0, 10.0, 50.0)}


def test_jawna_skala_pol_z_bazy_zostaje_przy_zmianie_skali(tmp_path):
    bazowa = tmp_path / "bazowa.toml"
    _zapisz_bazowa(bazowa)
    tekst = bazowa.read_text(encoding="utf-8")
    bazowa.write_text(tekst.replace("skala = 2.0", "skala = 2.0\nskala_pol = 3.0"), encoding="utf-8")
    definicja_toml = tmp_path / "seria.toml"
    _zapisz_serie(
        definicja_toml,
        bazowa,
        tmp_path / "wyniki",
        """[[warianty]]
nazwa = "s9"
"obserwacje.skala" = 9.0""",
    )
    definicja = seria.wczytaj_serie(definicja_toml)
    plan = seria.rozwin_serie(definicja)[0]

    cfg = seria.zbuduj_konfiguracje(definicja, plan, seria.wczytaj_baze(bazowa))

    # skala_pol podana jawnie zostaje, skala_agentow bierze skalę z wariantu
    assert skale_wejsc(cfg["obserwacje"]) == (3.0, 9.0)


def test_k2_tworzy_18_poprawnych_konfiguracji():
    """Definicja K2 łączy sześć wariantów z trzema ziarnami."""
    definicja = seria.wczytaj_serie(KATALOG_REPO / "konfiguracje/kalibracja/K2.toml")
    bazowa = seria.wczytaj_konfiguracje(KATALOG_REPO / definicja.bazowa)
    plany = seria.rozwin_serie(definicja)

    konfiguracje = [
        seria.zbuduj_konfiguracje(definicja, plan, bazowa) for plan in plany
    ]

    assert len(konfiguracje) == 18
    assert {
        (cfg["ewolucja"]["T"], cfg["zasoby"]["alfa"], cfg["przebieg"]["ziarno"])
        for cfg in konfiguracje
    } == {
        (T, alfa, ziarno)
        for T in (30.0, 50.0, 70.0)
        for alfa in (0.85, 1.0)
        for ziarno in (501, 502, 503)
    }
    assert {cfg["obserwacje"]["skala"] for cfg in konfiguracje} == {50.0}
    assert {cfg["siec"]["tau"] for cfg in konfiguracje} == {2.0}
    assert {cfg["siec"]["h"] for cfg in konfiguracje} == {8}
    assert {cfg["ewolucja"]["E0"] for cfg in konfiguracje} == {50.0}
    assert {cfg["przebieg"]["pokolenia"] for cfg in konfiguracje} == {30}


def test_k2b_tworzy_27_poprawnych_konfiguracji():
    """Definicja K2b łączy dziewięć wariantów z trzema ziarnami."""
    definicja = seria.wczytaj_serie(
        KATALOG_REPO / "konfiguracje/kalibracja/K2b.toml"
    )
    bazowa = seria.wczytaj_konfiguracje(KATALOG_REPO / definicja.bazowa)
    plany = seria.rozwin_serie(definicja)

    konfiguracje = [
        seria.zbuduj_konfiguracje(definicja, plan, bazowa) for plan in plany
    ]

    assert len(konfiguracje) == 27
    assert {
        (cfg["ewolucja"]["T"], cfg["zasoby"]["alfa"], cfg["przebieg"]["ziarno"])
        for cfg in konfiguracje
    } == {
        (T, alfa, ziarno)
        for T in (40.0, 50.0, 60.0)
        for alfa in (0.90, 0.95, 1.0)
        for ziarno in (501, 502, 503)
    }
    assert {cfg["obserwacje"]["skala"] for cfg in konfiguracje} == {50.0}
    assert {cfg["siec"]["tau"] for cfg in konfiguracje} == {2.0}
    assert {cfg["siec"]["h"] for cfg in konfiguracje} == {8}
    assert {cfg["ewolucja"]["E0"] for cfg in konfiguracje} == {50.0}
    assert {cfg["przebieg"]["pokolenia"] for cfg in konfiguracje} == {30}


def test_k2b_walidacja_tworzy_27_konfiguracji_na_nowych_ziarnach():
    """Walidacja powtarza siatkę K2b dla trzech nowych ziaren."""
    definicja = seria.wczytaj_serie(
        KATALOG_REPO / "konfiguracje/kalibracja/K2b_walidacja.toml"
    )
    bazowa = seria.wczytaj_konfiguracje(KATALOG_REPO / definicja.bazowa)
    plany = seria.rozwin_serie(definicja)
    konfiguracje = [
        seria.zbuduj_konfiguracje(definicja, plan, bazowa) for plan in plany
    ]

    assert len(konfiguracje) == 27
    assert {
        (cfg["ewolucja"]["T"], cfg["zasoby"]["alfa"], cfg["przebieg"]["ziarno"])
        for cfg in konfiguracje
    } == {
        (T, alfa, ziarno)
        for T in (40.0, 50.0, 60.0)
        for alfa in (0.90, 0.95, 1.0)
        for ziarno in (504, 505, 506)
    }
    assert {cfg["zapis"]["katalog"] for cfg in konfiguracje} == {
        str(
            Path("wyniki/K2b_walidacja")
            / f"K2b_walidacja_T{T}_a{alfa}_z{ziarno}"
        )
        for T in ("40", "50", "60")
        for alfa in ("0.90", "0.95", "1")
        for ziarno in (504, 505, 506)
    }
    assert {cfg["obserwacje"]["skala"] for cfg in konfiguracje} == {50.0}
    assert {cfg["siec"]["tau"] for cfg in konfiguracje} == {2.0}
    assert {cfg["siec"]["h"] for cfg in konfiguracje} == {8}
    assert {cfg["ewolucja"]["E0"] for cfg in konfiguracje} == {50.0}
    assert {cfg["przebieg"]["pokolenia"] for cfg in konfiguracje} == {30}


def test_k5_tworzy_dwa_powtorzenia_konfiguracji_referencyjnej():
    """K5 uruchamia dwa identyczne modele z ziarnem 801 w osobnych katalogach."""
    definicja = seria.wczytaj_serie(KATALOG_REPO / "konfiguracje/kalibracja/K5.toml")
    bazowa = seria.wczytaj_konfiguracje(KATALOG_REPO / definicja.bazowa)
    plany = seria.rozwin_serie(definicja)
    konfiguracje = [
        seria.zbuduj_konfiguracje(definicja, plan, bazowa) for plan in plany
    ]

    assert [plan.identyfikator for plan in plany] == ["K5_a_z801", "K5_b_z801"]
    assert len(konfiguracje) == 2
    assert {Path(cfg["zapis"]["katalog"]) for cfg in konfiguracje} == {
        Path("wyniki/K5/K5_a_z801"),
        Path("wyniki/K5/K5_b_z801"),
    }
    for cfg in konfiguracje:
        assert cfg["przebieg"] == {"ziarno": 801, "pokolenia": 500, "kroki": 300}
        assert cfg["obserwacje"]["skala"] == 50.0
        assert cfg["siec"] == {"tryb": "softmax", "tau": 2.0, "h": 8}
        assert cfg["zasoby"]["alfa"] == 0.95
        assert cfg["ewolucja"]["T"] == 40.0
        assert cfg["ewolucja"]["r"] == 0.025
        assert cfg["ewolucja"]["sigma"] == 0.4
        assert cfg["ewolucja"]["R"] == 2


def test_zbuduj_konfiguracje_naklada_stale_wariant_i_pola_automatyczne(tmp_path):
    """Konfiguracja przebiegu otrzymuje zmiany wspólne, wariant, ziarno i katalog."""
    bazowa_toml = tmp_path / "bazowa.toml"
    definicja_toml = tmp_path / "seria.toml"
    katalog = tmp_path / "wyniki"
    _zapisz_bazowa(bazowa_toml)
    _zapisz_definicje(definicja_toml, bazowa_toml, katalog)
    definicja = seria.wczytaj_serie(definicja_toml)
    bazowa = seria.wczytaj_konfiguracje(bazowa_toml)
    plan = seria.rozwin_serie(definicja)[0]

    cfg = seria.zbuduj_konfiguracje(definicja, plan, bazowa)

    assert cfg["przebieg"]["pokolenia"] == 2
    assert cfg["obserwacje"]["skala"] == 2.0
    assert cfg["przebieg"]["ziarno"] == 11
    assert cfg["zapis"]["katalog"] == str(katalog / "test_niska_z11")
    assert bazowa["przebieg"]["pokolenia"] == 1


@pytest.mark.parametrize("bez_dylematow", [False, True])
def test_wykonaj_serie_zapisuje_wyniki_i_status_kazdego_przebiegu(
    tmp_path, bez_dylematow
):
    """Mała seria tworzy osobne wyniki i końcowy status dla każdego przebiegu."""
    bazowa = tmp_path / "bazowa.toml"
    definicja_toml = tmp_path / "seria.toml"
    katalog = tmp_path / "wyniki"
    _zapisz_bazowa(bazowa)
    _zapisz_definicje(
        definicja_toml,
        bazowa,
        katalog,
        ziarna=(11, 12),
        warianty=("jeden",),
        bez_dylematow=bez_dylematow,
    )

    statusy = seria.wykonaj_serie(seria.wczytaj_serie(definicja_toml))

    assert [status["status"] for status in statusy] == ["zakonczony", "zakonczony"]
    assert all(float(status["czas_s"]) >= 0 for status in statusy)
    assert [wiersz["status"] for wiersz in _wczytaj_statusy(katalog / "status.csv")] == [
        "zakonczony",
        "zakonczony",
    ]
    oczekiwane_pliki = {"konfiguracja.json", "pokolenia.csv", "agenci.csv"}
    if not bez_dylematow:
        oczekiwane_pliki.add("dylematy.csv")
    for ziarno in (11, 12):
        katalog_przebiegu = katalog / f"test_jeden_z{ziarno}"
        assert {p.name for p in katalog_przebiegu.iterdir()} == oczekiwane_pliki
        with (katalog_przebiegu / "konfiguracja.json").open(encoding="utf-8") as plik:
            cfg = json.load(plik)["konfiguracja"]
        assert cfg["przebieg"]["ziarno"] == ziarno
        assert cfg["zapis"]["dylematy"] is (not bez_dylematow)


def test_wykonaj_serie_nie_nadpisuje_istniejacych_wynikow(tmp_path):
    """Ponowne uruchomienie zachowuje pliki, status i czas gotowego przebiegu."""
    bazowa = tmp_path / "bazowa.toml"
    definicja_toml = tmp_path / "seria.toml"
    katalog = tmp_path / "wyniki"
    _zapisz_bazowa(bazowa)
    _zapisz_definicje(
        definicja_toml,
        bazowa,
        katalog,
        ziarna=(11,),
        warianty=("jeden",),
    )
    definicja = seria.wczytaj_serie(definicja_toml)
    seria.wykonaj_serie(definicja)
    status_przed = (katalog / "status.csv").read_bytes()
    konfiguracja = katalog / "test_jeden_z11" / "konfiguracja.json"
    zawartosc_przed = konfiguracja.read_bytes()
    czas_pliku = konfiguracja.stat().st_mtime_ns

    statusy = seria.wykonaj_serie(definicja)

    assert statusy[0]["status"] == "zakonczony"
    assert (katalog / "status.csv").read_bytes() == status_przed
    assert konfiguracja.read_bytes() == zawartosc_przed
    assert konfiguracja.stat().st_mtime_ns == czas_pliku
    with pytest.raises(seria.BladSerii, match="pomiar wymaga pustych"):
        seria.wykonaj_serie(definicja, wznawiaj=False)


def test_wykonaj_serie_chroni_niepusty_katalog_bez_statusu(tmp_path):
    bazowa = tmp_path / "bazowa.toml"
    definicja_toml = tmp_path / "seria.toml"
    katalog = tmp_path / "wyniki"
    _zapisz_bazowa(bazowa)
    _zapisz_definicje(definicja_toml, bazowa, katalog, ziarna=(11,), warianty=("jeden",))
    katalog_przebiegu = katalog / "test_jeden_z11"
    katalog_przebiegu.mkdir(parents=True)
    plik = katalog_przebiegu / "agenci.csv"
    plik.write_bytes(b"istniejace wyniki\n")

    [status] = seria.wykonaj_serie(seria.wczytaj_serie(definicja_toml))

    assert status["status"] == "pominiety"
    assert plik.read_bytes() == b"istniejace wyniki\n"


def test_wznowienie_odrzuca_zmiane_konfiguracji(tmp_path, monkeypatch):
    bazowa = tmp_path / "bazowa.toml"
    definicja_toml = tmp_path / "seria.toml"
    katalog = tmp_path / "wyniki"
    _zapisz_bazowa(bazowa)
    _zapisz_definicje(definicja_toml, bazowa, katalog, ziarna=(11,), warianty=("jeden",))

    def przerwij(*_args, **_kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as zmiany:
        zmiany.setattr(seria, "uruchom_przebieg", przerwij)
        with pytest.raises(KeyboardInterrupt):
            seria.wykonaj_serie(seria.wczytaj_serie(definicja_toml))

    status_przed = (katalog / "status.csv").read_bytes()
    plik = katalog / "test_jeden_z11" / "konfiguracja.json"
    konfiguracja_przed = plik.read_bytes()
    _zapisz_definicje(definicja_toml, bazowa, katalog, ziarna=(11,), warianty=("jeden",), bez_dylematow=True)

    with pytest.raises(seria.BladSerii, match="zapisana konfiguracja różni się"):
        seria.wykonaj_serie(seria.wczytaj_serie(definicja_toml))
    assert (katalog / "status.csv").read_bytes() == status_przed
    assert plik.read_bytes() == konfiguracja_przed


def test_wykonaj_serie_kontynuuje_po_bledzie_jednego_przebiegu(tmp_path, monkeypatch):
    """Błąd jednego ziarna jest zapisany, ale nie zatrzymuje następnego przebiegu."""
    bazowa = tmp_path / "bazowa.toml"
    definicja_toml = tmp_path / "seria.toml"
    katalog = tmp_path / "wyniki"
    _zapisz_bazowa(bazowa)
    _zapisz_definicje(
        definicja_toml,
        bazowa,
        katalog,
        ziarna=(11, 12),
        warianty=("jeden",),
    )

    def uruchom_lub_zglos_blad(cfg, *, po_pokoleniu):
        if cfg["przebieg"]["ziarno"] == 11:
            raise RuntimeError("celowy błąd testu")

    monkeypatch.setattr(seria, "uruchom_przebieg", uruchom_lub_zglos_blad)

    statusy = seria.wykonaj_serie(seria.wczytaj_serie(definicja_toml))

    assert [status["status"] for status in statusy] == ["blad", "zakonczony"]
    assert "celowy błąd testu" in statusy[0]["blad"]
    assert [wiersz["status"] for wiersz in _wczytaj_statusy(katalog / "status.csv")] == [
        "blad",
        "zakonczony",
    ]


def test_wczytaj_serie_odrzuca_nadpisanie_pola_ustawianego_automatycznie(tmp_path):
    """Ziarno i katalog wyników nie mogą zostać ukryte w zmianach wariantu."""
    definicja_toml = tmp_path / "seria.toml"
    definicja_toml.write_text(
        """
[seria]
nazwa = "test"
bazowa = "bazowa.toml"
katalog = "wyniki"
ziarna = [1]

[[warianty]]
nazwa = "bledny"
"przebieg.ziarno" = 999
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(seria.BladSerii, match=r"przebieg\.ziarno.*automatycznie"):
        seria.wczytaj_serie(definicja_toml)


@pytest.mark.parametrize(
    ("fragment", "zamiana", "komunikat"),
    [
        ("[seria]", "[", "niepoprawna składnia"),
        ("[seria]", "[obca]", "nieznana sekcja"),
        ('nazwa = "test"', 'nazwa = "../test"', r"seria\.nazwa"),
        ('nazwa = "test"', "nazwa = 5", r"seria\.nazwa"),
        ("katalog = ", "litera = ", r"seria\.litera"),
        ("ziarna = [11, 12]", "ziarna = []", "niepustą listą"),
        ("ziarna = [11, 12]", "ziarna = [11, -1]", "całkowitymi"),
        ("ziarna = [11, 12]", "ziarna = [11, 11]", "nie mogą się powtarzać"),
        ("[stale]", "[stale]\n\"skala\" = 1.0", r"sekcja\.pole"),
        ('nazwa = "wysoka"', 'nazwa = "niska"', "nazwy wariantów nie mogą"),
    ],
)
def test_wczytaj_serie_odrzuca_nieprawidlowa_definicje(tmp_path, fragment, zamiana, komunikat):
    plik = tmp_path / "seria.toml"
    _zapisz_definicje(plik, tmp_path / "bazowa.toml", tmp_path / "wyniki")
    tresc = plik.read_text(encoding="utf-8")
    assert fragment in tresc
    plik.write_text(tresc.replace(fragment, zamiana, 1), encoding="utf-8")

    with pytest.raises(seria.BladSerii, match=komunikat):
        seria.wczytaj_serie(plik)


def test_zbuduj_konfiguracje_odrzuca_literowke_w_wariancie(tmp_path):
    bazowa = tmp_path / "bazowa.toml"
    plik = tmp_path / "seria.toml"
    _zapisz_bazowa(bazowa)
    _zapisz_definicje(plik, bazowa, tmp_path / "wyniki")
    tresc = plik.read_text(encoding="utf-8")
    plik.write_text(tresc.replace("obserwacje.skala", "obserwacje.sklala"), encoding="utf-8")
    definicja = seria.wczytaj_serie(plik)
    plan = seria.rozwin_serie(definicja)[0]

    with pytest.raises(seria.BladSerii, match=r"warianty\.niska\.obserwacje\.sklala"):
        seria.zbuduj_konfiguracje(definicja, plan, seria.wczytaj_konfiguracje(bazowa))


def _zapisz_serie(sciezka, bazowa, katalog, warianty: str) -> None:
    """Definicja z jednym ziarnem i podanymi tabelami [[warianty]] (tekst TOML)."""
    sciezka.write_text(
        f"""
[seria]
nazwa = "test"
bazowa = "{bazowa.as_posix()}"
katalog = "{katalog.as_posix()}"
ziarna = [11]

{warianty}
""".strip(),
        encoding="utf-8",
    )


def test_seria_z_wariantami_prog_i_top_na_wspolnej_bazie(tmp_path):
    """Wariant może podać pole znane schematowi, którego nie ma w bazie (ewolucja.q)."""
    bazowa = tmp_path / "bazowa.toml"
    definicja_toml = tmp_path / "seria.toml"
    _zapisz_bazowa(bazowa)   # baza bez selekcja i q – jak referencyjna.toml z KM3
    _zapisz_serie(
        definicja_toml,
        bazowa,
        tmp_path / "wyniki",
        """[[warianty]]
nazwa = "prog"
"ewolucja.selekcja" = "prog"

[[warianty]]
nazwa = "top"
"ewolucja.selekcja" = "top"
"ewolucja.q" = 0.5""",
    )
    definicja = seria.wczytaj_serie(definicja_toml)

    prog, top = (
        seria.zbuduj_konfiguracje(definicja, plan, seria.wczytaj_baze(bazowa))
        for plan in seria.rozwin_serie(definicja)
    )
    assert prog["ewolucja"]["selekcja"] == "prog" and "q" not in prog["ewolucja"]
    assert (top["ewolucja"]["selekcja"], top["ewolucja"]["q"]) == ("top", 0.5)

    statusy = seria.wykonaj_serie(definicja)
    assert [s["status"] for s in statusy] == ["zakonczony", "zakonczony"]


def test_domyslne_zalezne_od_innych_pol_liczone_po_nalozeniu_wariantu(tmp_path):
    """obserwacje.skala bez wartości w bazie = c_max z wariantu, nie z bazy."""
    bazowa = tmp_path / "bazowa.toml"
    _zapisz_bazowa(bazowa)
    tekst = bazowa.read_text(encoding="utf-8")
    bazowa.write_text(tekst.replace("skala = 2.0", ""), encoding="utf-8")   # skala domyślna
    definicja_toml = tmp_path / "seria.toml"
    _zapisz_serie(
        definicja_toml,
        bazowa,
        tmp_path / "wyniki",
        """[[warianty]]
nazwa = "c4"
"zasoby.c_max" = 4.0""",
    )
    definicja = seria.wczytaj_serie(definicja_toml)
    plan = seria.rozwin_serie(definicja)[0]

    cfg = seria.zbuduj_konfiguracje(definicja, plan, seria.wczytaj_baze(bazowa))

    assert cfg["obserwacje"]["skala"] == 4.0   # przy bazie z domyślnymi byłoby 2.0
    assert "skala" not in seria.wczytaj_baze(bazowa)["obserwacje"]   # baza nietknięta


def test_wczytaj_baze_zglasza_bledna_baze_od_razu(tmp_path):
    bazowa = tmp_path / "bazowa.toml"
    _zapisz_bazowa(bazowa)
    tekst = bazowa.read_text(encoding="utf-8")
    bazowa.write_text(tekst.replace("N = 2", "N = 0"), encoding="utf-8")

    with pytest.raises(BladKonfiguracji, match=r"populacja\.N"):
        seria.wczytaj_baze(bazowa)


def test_wariant_z_polem_spoza_schematu_jest_odrzucany(tmp_path):
    bazowa = tmp_path / "bazowa.toml"
    definicja_toml = tmp_path / "seria.toml"
    _zapisz_bazowa(bazowa)
    _zapisz_serie(
        definicja_toml,
        bazowa,
        tmp_path / "wyniki",
        """[[warianty]]
nazwa = "zly"
"ewolucja.qq" = 0.3""",
    )
    definicja = seria.wczytaj_serie(definicja_toml)
    plan = seria.rozwin_serie(definicja)[0]

    with pytest.raises(seria.BladSerii, match=r"warianty\.zly\.ewolucja\.qq"):
        seria.zbuduj_konfiguracje(definicja, plan, seria.wczytaj_baze(bazowa))
