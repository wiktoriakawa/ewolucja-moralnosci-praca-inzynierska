"""Definicja, rozwijanie i wykonywanie serii przebiegów."""

import csv
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import re
from time import perf_counter
import tomllib

from moralnosc.konfiguracja import (
    DOZWOLONE_POLA,
    waliduj_konfiguracje,
    wczytaj_konfiguracje,
)
from moralnosc.petla import uruchom_przebieg
from moralnosc.zapis import PLIKI_WYNIKOW, przygotuj_zapis, zablokuj_katalog_wynikow


KOLUMNY_STATUSU = (
    "id",
    "wariant",
    "ziarno",
    "status",
    "czas_s",
    "katalog",
    "blad",
)
DOZWOLONA_NAZWA = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
POLA_AUTOMATYCZNE = {"przebieg.ziarno", "zapis.katalog"}


class BladSerii(ValueError):
    """Błąd struktury lub wartości w definicji serii."""


@dataclass(frozen=True, slots=True)
class Wariant:
    """Nazwa wariantu i zmiany nakładane na konfigurację bazową."""

    nazwa: str
    zmiany: dict[str, object]


@dataclass(frozen=True, slots=True)
class DefinicjaSerii:
    """Wczytana definicja serii przed rozwinięciem wariantów i ziaren."""

    nazwa: str
    bazowa: Path
    katalog: Path
    ziarna: tuple[int, ...]
    stale: dict[str, object]
    warianty: tuple[Wariant, ...]


@dataclass(frozen=True, slots=True)
class PlanPrzebiegu:
    """Jedno połączenie wariantu i ziarna wraz z katalogiem wyników."""

    identyfikator: str
    wariant: Wariant
    ziarno: int
    katalog: Path


def _blad(pole: str, przyczyna: str) -> None:
    raise BladSerii(f"{pole}: {przyczyna}")


def _tekst(tabela: dict, pole: str, sciezka: str) -> str:
    if pole not in tabela:
        _blad(sciezka, "brak wymaganego parametru")
    wartosc = tabela[pole]
    if type(wartosc) is not str or not wartosc:
        _blad(sciezka, "wartość musi być niepustym tekstem")
    return wartosc


def _nazwa(tabela: dict, pole: str, sciezka: str) -> str:
    wartosc = _tekst(tabela, pole, sciezka)
    if DOZWOLONA_NAZWA.fullmatch(wartosc) is None:
        _blad(sciezka, "dozwolone są litery, cyfry oraz znaki '.', '_' i '-'")
    return wartosc


def _zmiany(tabela: object, sciezka: str) -> dict[str, object]:
    if type(tabela) is not dict:
        _blad(sciezka, "wartość musi być tabelą TOML")
    wynik: dict[str, object] = {}
    for klucz, wartosc in tabela.items():
        if type(klucz) is not str or klucz.count(".") != 1:
            _blad(sciezka, "każdy klucz zmiany musi mieć postać 'sekcja.pole'")
        if klucz in POLA_AUTOMATYCZNE:
            _blad(f"{sciezka}.{klucz}", "wartość jest ustawiana automatycznie")
        wynik[klucz] = wartosc
    return wynik


def wczytaj_serie(sciezka: str | Path) -> DefinicjaSerii:
    """Wczytuje i sprawdza definicję serii zgodną z ustalonym formatem."""
    try:
        with open(sciezka, "rb") as plik:
            dane = tomllib.load(plik)
    except tomllib.TOMLDecodeError as blad:
        raise BladSerii(f"plik TOML: niepoprawna składnia ({blad})") from blad

    dozwolone_sekcje = {"seria", "stale", "warianty"}
    nieznane = sorted(set(dane) - dozwolone_sekcje)
    if nieznane:
        _blad(nieznane[0], "nieznana sekcja definicji serii")

    if type(dane.get("seria")) is not dict:
        _blad("seria", "brak wymaganej tabeli")
    seria = dane["seria"]
    dozwolone_pola = {"nazwa", "bazowa", "katalog", "ziarna"}
    nieznane_pola = sorted(set(seria) - dozwolone_pola)
    if nieznane_pola:
        _blad(f"seria.{nieznane_pola[0]}", "nieznany parametr")

    nazwa = _nazwa(seria, "nazwa", "seria.nazwa")
    bazowa = Path(_tekst(seria, "bazowa", "seria.bazowa"))
    katalog = Path(_tekst(seria, "katalog", "seria.katalog"))

    ziarna_dane = seria.get("ziarna")
    if type(ziarna_dane) is not list or not ziarna_dane:
        _blad("seria.ziarna", "wartość musi być niepustą listą")
    if any(type(ziarno) is not int or ziarno < 0 for ziarno in ziarna_dane):
        _blad("seria.ziarna", "ziarna muszą być liczbami całkowitymi >= 0")
    if len(ziarna_dane) != len(set(ziarna_dane)):
        _blad("seria.ziarna", "ziarna nie mogą się powtarzać")

    stale = _zmiany(dane.get("stale", {}), "stale")
    warianty_dane = dane.get("warianty")
    if type(warianty_dane) is not list or not warianty_dane:
        _blad("warianty", "wymagana jest co najmniej jedna tabela [[warianty]]")

    warianty = []
    nazwy_wariantow = set()
    for numer, tabela in enumerate(warianty_dane):
        sciezka_wariantu = f"warianty[{numer}]"
        if type(tabela) is not dict:
            _blad(sciezka_wariantu, "wariant musi być tabelą TOML")
        nazwa_wariantu = _nazwa(tabela, "nazwa", f"{sciezka_wariantu}.nazwa")
        if nazwa_wariantu in nazwy_wariantow:
            _blad(f"{sciezka_wariantu}.nazwa", "nazwy wariantów nie mogą się powtarzać")
        nazwy_wariantow.add(nazwa_wariantu)
        warianty.append(
            Wariant(
                nazwa=nazwa_wariantu,
                zmiany=_zmiany(
                    {klucz: wartosc for klucz, wartosc in tabela.items() if klucz != "nazwa"},
                    sciezka_wariantu,
                ),
            )
        )

    return DefinicjaSerii(
        nazwa=nazwa,
        bazowa=bazowa,
        katalog=katalog,
        ziarna=tuple(ziarna_dane),
        stale=stale,
        warianty=tuple(warianty),
    )


def rozwin_serie(definicja: DefinicjaSerii) -> list[PlanPrzebiegu]:
    """Tworzy plan obejmujący każdą kombinację wariantu i ziarna."""
    plany = []
    for wariant in definicja.warianty:
        for ziarno in definicja.ziarna:
            identyfikator = f"{definicja.nazwa}_{wariant.nazwa}_z{ziarno}"
            plany.append(
                PlanPrzebiegu(
                    identyfikator=identyfikator,
                    wariant=wariant,
                    ziarno=ziarno,
                    katalog=definicja.katalog / identyfikator,
                )
            )
    return plany


def wczytaj_baze(sciezka: str | Path) -> dict:
    """Konfiguracja bazowa serii bez wartości domyślnych (surowy TOML).

    Błędną bazę zgłasza od razu; domyślne uzupełnia walidacja po nałożeniu zmian serii.
    """
    wczytaj_konfiguracje(sciezka)   # tylko sprawdzenie – wynik z domyślnymi odrzucamy
    with open(sciezka, "rb") as plik:
        return tomllib.load(plik)


def _naloz_zmiany(cfg: dict, zmiany: dict[str, object], zrodlo: str) -> None:
    for sciezka, wartosc in zmiany.items():
        sekcja, pole = sciezka.split(".")
        # schemat, a nie baza: wariant może podać pole, którego baza nie ma (np. ewolucja.q)
        if pole not in DOZWOLONE_POLA.get(sekcja, set()):
            _blad(f"{zrodlo}.{sciezka}", "nieznany parametr konfiguracji")
        cfg.setdefault(sekcja, {})[pole] = wartosc


def zbuduj_konfiguracje(
    definicja: DefinicjaSerii,
    plan: PlanPrzebiegu,
    bazowa: dict,
) -> dict:
    """Składa i waliduje konfigurację jednego planowanego przebiegu.

    bazowa – najlepiej z wczytaj_baze: wartości domyślne zależne od innych pól
    (np. obserwacje.skala od c_max) liczą się wtedy po nałożeniu wariantu.
    """
    cfg = deepcopy(bazowa)
    _naloz_zmiany(cfg, definicja.stale, "stale")
    _naloz_zmiany(cfg, plan.wariant.zmiany, f"warianty.{plan.wariant.nazwa}")
    cfg["przebieg"]["ziarno"] = plan.ziarno
    cfg["zapis"]["katalog"] = str(plan.katalog)
    return waliduj_konfiguracje(cfg)


def _zapisz_statusy(katalog: Path, statusy: list[dict[str, object]]) -> None:
    """Zapisuje aktualny stan całej serii atomowo do status.csv."""
    katalog.mkdir(parents=True, exist_ok=True)
    sciezka = katalog / "status.csv"
    tymczasowa = katalog / ".status.csv.tmp"
    with tymczasowa.open("w", encoding="utf-8", newline="") as plik:
        writer = csv.DictWriter(plik, fieldnames=KOLUMNY_STATUSU)
        writer.writeheader()
        writer.writerows(statusy)
    tymczasowa.replace(sciezka)


def _wczytaj_statusy(definicja: DefinicjaSerii, plany: list[PlanPrzebiegu]) -> dict[str, dict[str, object]]:
    sciezka = definicja.katalog / "status.csv"
    plany_po_id = {plan.identyfikator: plan for plan in plany}
    wynik = {}
    try:
        plik = sciezka.open(encoding="utf-8", newline="")
    except FileNotFoundError:
        return wynik
    with plik:
        wiersze = csv.DictReader(plik, strict=True)
        try:
            if wiersze.fieldnames != list(KOLUMNY_STATUSU):
                _blad(str(sciezka), "nieprawidłowy nagłówek")
            for wiersz in wiersze:
                if None in wiersz or None in wiersz.values():
                    _blad(str(sciezka), "niekompletny wiersz")
                identyfikator = wiersz["id"]
                plan = plany_po_id.get(identyfikator)
                if plan is None or identyfikator in wynik:
                    _blad(str(sciezka), f"niezgodny lub zduplikowany przebieg {identyfikator}")
                ziarno = int(wiersz["ziarno"])
                if (
                    ziarno != plan.ziarno
                    or wiersz["wariant"] != plan.wariant.nazwa
                    or Path(wiersz["katalog"]).resolve() != plan.katalog.resolve()
                ):
                    _blad(str(sciezka), f"niezgodny plan przebiegu {identyfikator}")
                if wiersz["status"] not in {"oczekuje", "w_toku", "przerwany", "zakonczony", "pominiety", "blad"}:
                    _blad(str(sciezka), f"nieznany status przebiegu {identyfikator}")
                wynik[identyfikator] = {**wiersz, "ziarno": ziarno}
        except BladSerii:
            raise
        except (ValueError, csv.Error) as blad:
            raise BladSerii(f"{sciezka}: nie można odczytać statusów ({blad})") from blad
    return wynik


def _sprawdz_wznowienie(plan: PlanPrzebiegu, cfg: dict, zakonczony: bool) -> None:
    pliki = [plan.katalog / nazwa for nazwa in PLIKI_WYNIKOW]
    for plik in pliki:
        if plik.is_symlink() or (plik.exists() and not plik.is_file()):
            _blad(plan.identyfikator, f"nieoczekiwany typ pliku wynikowego {plik}")
    oczekiwane = pliki if cfg["zapis"]["dylematy"] else pliki[:-1]
    if zakonczony and not all(plik.is_file() for plik in oczekiwane):
        _blad(plan.identyfikator, "brakuje plików ukończonego przebiegu")
    if not zakonczony and not (plan.katalog.exists() and any(plan.katalog.iterdir())):
        return

    try:
        zapisana = json.loads(pliki[0].read_text(encoding="utf-8"))["konfiguracja"]
    except (OSError, ValueError, KeyError, TypeError) as blad:
        raise BladSerii(f"{plan.identyfikator}: brak wiarygodnej konfiguracji zapisanych wyników") from blad
    if zapisana != cfg:
        _blad(plan.identyfikator, "zapisana konfiguracja różni się od bieżącego planu")


def wykonaj_serie(
    definicja: DefinicjaSerii,
    *,
    raportuj_postep: Callable[[int, int, str], None] | None = None,
    wznawiaj: bool = True,
) -> list[dict[str, object]]:
    """Wykonuje serię od nowa lub wznawia ją na podstawie zapisanych statusów."""
    with zablokuj_katalog_wynikow(definicja.katalog):
        return _wykonaj_serie(definicja, raportuj_postep, wznawiaj)


def _wykonaj_serie(
    definicja: DefinicjaSerii,
    raportuj_postep: Callable[[int, int, str], None] | None,
    wznawiaj: bool,
) -> list[dict[str, object]]:
    bazowa = wczytaj_baze(definicja.bazowa)
    plany = rozwin_serie(definicja)
    poprzednie = _wczytaj_statusy(definicja, plany)
    if not wznawiaj and any(plan.katalog.exists() and any(plan.katalog.iterdir()) for plan in plany):
        _blad(definicja.nazwa, "pomiar wymaga pustych katalogów przebiegów")
    if not wznawiaj:
        poprzednie = {}
    statusy = [
        poprzednie.get(plan.identyfikator, {
            "id": plan.identyfikator,
            "wariant": plan.wariant.nazwa,
            "ziarno": plan.ziarno,
            "status": "oczekuje",
            "czas_s": "",
            "katalog": str(plan.katalog),
            "blad": "",
        })
        for plan in plany
    ]
    odzyskiwane = {}
    for plan, status in zip(plany, statusy, strict=True):
        if plan.katalog.is_symlink() or plan.katalog.is_junction():
            _blad(plan.identyfikator, "katalog przebiegu jest dowiązaniem")
        if status["status"] in {"zakonczony", "w_toku", "przerwany"}:
            cfg = zbuduj_konfiguracje(definicja, plan, bazowa)
            _sprawdz_wznowienie(plan, cfg, zakonczony=status["status"] == "zakonczony")
            odzyskiwane[plan.identyfikator] = cfg
    _zapisz_statusy(definicja.katalog, statusy)

    for numer, (plan, status) in enumerate(zip(plany, statusy, strict=True), start=1):
        if raportuj_postep is not None:
            raportuj_postep(numer, len(plany), plan.identyfikator)
        if status["status"] == "zakonczony":
            continue

        cfg = odzyskiwane.get(plan.identyfikator)
        with zablokuj_katalog_wynikow(plan.katalog):
            if cfg is None and plan.katalog.exists() and any(plan.katalog.iterdir()):
                if status["status"] != "blad":
                    status.update(status="pominiety", blad="niepusty katalog bez statusu umożliwiającego wznowienie")
                    _zapisz_statusy(definicja.katalog, statusy)
                continue
            if cfg is not None:
                _sprawdz_wznowienie(plan, cfg, zakonczony=False)

            poczatek = perf_counter()
            try:
                if cfg is None:
                    cfg = zbuduj_konfiguracje(definicja, plan, bazowa)
                status.update(status="w_toku", czas_s="", blad="")
                _zapisz_statusy(definicja.katalog, statusy)
                callback = przygotuj_zapis(cfg)
                uruchom_przebieg(cfg, po_pokoleniu=callback)
            except KeyboardInterrupt:
                status["status"] = "przerwany"
                status["czas_s"] = round(perf_counter() - poczatek, 3)
                _zapisz_statusy(definicja.katalog, statusy)
                raise
            except Exception as blad:
                status["status"] = "blad"
                status["blad"] = f"{type(blad).__name__}: {blad}"
            else:
                status["status"] = "zakonczony"
            status["czas_s"] = round(perf_counter() - poczatek, 3)
            _zapisz_statusy(definicja.katalog, statusy)

    return statusy
