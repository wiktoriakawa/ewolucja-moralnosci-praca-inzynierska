"""Formularz konfiguracji, uruchamiania i podsumowania pojedynczych przebiegów."""

from collections.abc import Iterator
from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import mkdtemp
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import warnings

from PIL import Image, ImageSequence, ImageTk

from moralnosc.konfiguracja import BladKonfiguracji, waliduj_konfiguracje, wczytaj_konfiguracje
from moralnosc.podsumowanie import kopiuj_wyniki, podsumuj_przebieg


KATALOG_REPO = Path(__file__).resolve().parents[2]
KONFIGURACJA_BAZOWA = KATALOG_REPO / "konfiguracje" / "referencyjna_km4.toml"

PODSTAWOWE = (
    ("przebieg.ziarno", "Ziarno"),
    ("przebieg.pokolenia", "Liczba pokoleń"),
    ("przebieg.kroki", "Kroki na pokolenie"),
    ("populacja.N", "Liczba agentów"),
    ("zasoby.alfa", "Tempo odrostu zasobów (α)"),
    ("koszty.k_dar", "Mnożnik daru (k)"),
    ("koszty.p", "Szansa udanej kradzieży (p)"),
    ("ewolucja.R", "Promień narodzin (R)"),
)
ZAAWANSOWANE = (
    ("Sieć i obserwacje", (
        ("siec.h", "Neurony ukryte (h)"),
        ("siec.tryb", "Wybór akcji"),
        ("siec.tau", "Temperatura softmax (τ)"),
        ("obserwacje.skala_pol", "Skala zasobów pól"),
        ("obserwacje.skala_agentow", "Skala zasobów agentów"),
    )),
    ("Środowisko i koszty", (
        ("plansza.H", "Wysokość planszy"),
        ("plansza.W", "Szerokość planszy"),
        ("zasoby.c_min", "Minimalna pojemność pola"),
        ("zasoby.c_max", "Maksymalna pojemność pola"),
        ("koszty.m", "Koszt życia"),
        ("koszty.ruch", "Koszt ruchu"),
        ("koszty.s", "Kwota daru od dawcy"),
        ("koszty.c_k", "Koszt próby kradzieży"),
        ("koszty.x", "Maksymalny łup"),
    )),
    ("Selekcja i mutacja", (
        ("ewolucja.selekcja", "Tryb selekcji"),
        ("ewolucja.q", "Udział rodziców (q, od 0 do 1)"),
        ("ewolucja.T", "Próg reprodukcji (T)"),
        ("ewolucja.E0", "Zasoby początkowe agenta"),
        ("ewolucja.r", "Częstość mutacji (r lub auto)"),
        ("ewolucja.sigma", "Rozmiar mutacji (σ)"),
        ("ewolucja.w_max", "Limit wartości bezwzględnej wag"),
    )),
)
LISTY = {"siec.tryb": ("softmax", "argmax"), "ewolucja.selekcja": ("top", "prog")}
WYSOKOSC_PODGLADU = 320  # piksele


def _wartosc(klucz: str, tekst: str, domyslna: object) -> object:
    tekst = tekst.strip()
    if klucz in LISTY or (klucz == "ewolucja.r" and tekst == "auto"):
        return tekst
    try:
        if type(domyslna) is int:
            return int(tekst)
        return float(tekst.replace(",", "."))
    except ValueError as blad:
        raise BladKonfiguracji(f"{klucz}: wpisz poprawną wartość liczbową.") from blad


def _pokolenia_gif(tekst: str, liczba_pokolen: int) -> list[int]:
    try:
        numery = sorted({int(element) for element in re.split(r"[,\s]+", tekst.strip()) if element})
    except ValueError as blad:
        raise ValueError("Podaj numery pokoleń oddzielone przecinkiem lub spacją.") from blad
    if not numery or numery[0] < 0 or numery[-1] >= liczba_pokolen:
        raise ValueError(f"Podaj co najmniej jedno pokolenie do GIF-a z zakresu 0–{liczba_pokolen - 1}.")
    return numery


def _zapisz_toml(cfg: dict, sciezka: Path) -> None:
    """Zapisuje używany przez symulator schemat tabel z wartościami skalarnymi."""
    fragmenty = []
    for sekcja, pola in cfg.items():
        wiersze = [f"[{sekcja}]"]
        wiersze.extend(f"{klucz} = {json.dumps(wartosc, ensure_ascii=False)}" for klucz, wartosc in pola.items())
        fragmenty.append("\n".join(wiersze))
    sciezka.write_text("\n\n".join(fragmenty) + "\n", encoding="utf-8")


def _klatki_podgladu(gif: Image.Image) -> Iterator[tuple[Image.Image, int]]:
    """Zwraca w kółko wszystkie klatki GIF-a: obraz do WYSOKOSC_PODGLADU i czas w ms."""
    while True:
        for klatka in ImageSequence.Iterator(gif):
            skala = min(1.0, WYSOKOSC_PODGLADU / klatka.height)
            rozmiar = (round(klatka.width * skala), round(klatka.height * skala))
            obraz = klatka.convert("RGB").resize(rozmiar, Image.Resampling.LANCZOS)
            yield obraz, klatka.info.get("duration", 50)


class Formularz:
    def __init__(self, okno: tk.Tk) -> None:
        self.okno = okno
        self.bazowa = wczytaj_konfiguracje(KONFIGURACJA_BAZOWA)
        self.pola: dict[str, tk.StringVar] = {}
        self.kontrolki: dict[str, ttk.Entry | ttk.Combobox] = {}
        self.nazwa = tk.StringVar(value="przebieg")
        self.zapis_dylematow = tk.BooleanVar(value=False)
        self.zapis_gif = tk.BooleanVar(value=False)
        self.pokolenia_gif = tk.StringVar()
        self.status = tk.StringVar(value="Gotowe do uruchomienia.")
        self.proces: subprocess.Popen | None = None
        self.katalog: Path | None = None
        self.gif: Image.Image | None = None
        self.klatki: Iterator[tuple[Image.Image, int]] | None = None
        self.zadanie_animacji: str | None = None

        okno.title("Ewolucja moralności")
        ramka = ttk.Frame(okno, padding=16)
        ramka.pack(fill="both", expand=True)
        ttk.Label(ramka, text="Symulacja", font=("TkDefaultFont", 16, "bold")).pack(anchor="w")

        zakladki = ttk.Notebook(ramka)
        zakladki.pack(fill="both", expand=True, pady=(12, 0))
        podstawowe = ttk.Frame(zakladki, padding=12)
        zaawansowane = ttk.Frame(zakladki, padding=12)
        zakladki.add(podstawowe, text="Podstawowe")
        zakladki.add(zaawansowane, text="Zaawansowane")
        self.zakladki = zakladki
        self.karta_wynikow = ttk.Frame(zakladki, padding=12)
        zakladki.add(self.karta_wynikow, text="Wyniki", state="disabled")
        self._zbuduj_wyniki(self.karta_wynikow)
        podstawowe.columnconfigure(1, weight=1)
        ttk.Label(podstawowe, text="Nazwa przebiegu").grid(row=0, column=0, sticky="w", padx=(0, 12))
        ttk.Entry(podstawowe, textvariable=self.nazwa, width=24).grid(row=0, column=1, sticky="w")
        self._dodaj_pola(podstawowe, PODSTAWOWE, start=1)
        zapis = ttk.Frame(podstawowe)
        zapis.grid(row=len(PODSTAWOWE) + 1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        ttk.Checkbutton(zapis, text="Zapisuj szczegóły dylematów (CSV)", variable=self.zapis_dylematow).pack(anchor="w")
        ttk.Checkbutton(zapis, text="Zapisuj animacje GIF", variable=self.zapis_gif).pack(anchor="w")
        ttk.Label(zapis, text="Numery pokoleń od 0 (np. 0, 10, 49)").pack(anchor="w", pady=(4, 0))
        self.pole_gif = ttk.Entry(zapis, textvariable=self.pokolenia_gif)
        self.pole_gif.pack(anchor="w")

        rozmieszczenie = ((0, 0, 1), (0, 1, 2), (1, 0, 1))
        for (tytul, pola), (wiersz, kolumna, wysokosc) in zip(ZAAWANSOWANE, rozmieszczenie, strict=True):
            grupa = ttk.LabelFrame(zaawansowane, text=tytul, padding=8)
            grupa.grid(row=wiersz, column=kolumna, rowspan=wysokosc, sticky="new", padx=4, pady=4)
            self._dodaj_pola(grupa, pola)

        ttk.Separator(ramka).pack(fill="x", pady=12)
        przyciski = ttk.Frame(ramka)
        przyciski.pack(fill="x")
        self.uruchom = ttk.Button(przyciski, text="Uruchom", command=self._uruchom)
        self.uruchom.pack(side="left")
        self.wyniki = ttk.Button(przyciski, text="Otwórz folder wyników", command=self._otworz_folder)
        self.wyniki.pack(side="left", padx=8)
        self.wyniki.state(["disabled"])
        self.gify = ttk.Button(przyciski, text="Otwórz GIF", command=self._otworz_gif)
        self.gify.pack(side="left")
        self.gify.state(["disabled"])
        ttk.Label(ramka, textvariable=self.status, wraplength=620).pack(anchor="w", pady=(8, 0))

        for zmienna in (self.zapis_gif, self.pola["siec.tryb"], self.pola["ewolucja.selekcja"]):
            zmienna.trace_add("write", self._odswiez_pola)
        self._odswiez_pola()

    def _zbuduj_wyniki(self, karta: ttk.Frame) -> None:
        """Karta z czterema liczbami, informacją o wymarciu, zapisem CSV i podglądem GIF-a."""
        karta.columnconfigure(0, weight=1)
        liczby = ttk.LabelFrame(karta, text="Podsumowanie przebiegu", padding=8)
        liczby.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        liczby.columnconfigure(1, weight=1)
        self.etykiety_liczb = []
        for wiersz in range(4):
            nazwa = ttk.Label(liczby)
            nazwa.grid(row=2 * wiersz, column=0, sticky="w", pady=(6, 0))
            wartosc = ttk.Label(liczby)
            wartosc.grid(row=2 * wiersz, column=1, sticky="e", pady=(6, 0))
            opis = ttk.Label(liczby, wraplength=300, foreground="gray35")
            opis.grid(row=2 * wiersz + 1, column=0, columnspan=2, sticky="w")
            self.etykiety_liczb.append((nazwa, wartosc, opis))
        self.wymarcie = ttk.Label(liczby, wraplength=300)
        self.wymarcie.grid(row=8, column=0, columnspan=2, sticky="w", pady=(10, 0))
        self.sciezka = ttk.Label(liczby, wraplength=300, foreground="gray35")
        self.sciezka.grid(row=9, column=0, columnspan=2, sticky="w", pady=(10, 0))
        ttk.Button(liczby, text="Zapisz CSV…", command=self._zapisz_csv).grid(
            row=10, column=0, sticky="w", pady=(8, 0)
        )
        self.zapisano = ttk.Label(liczby, wraplength=300, foreground="gray35")
        self.zapisano.grid(row=11, column=0, columnspan=2, sticky="w")

        podglad = ttk.LabelFrame(karta, text="Podgląd animacji", padding=8)
        podglad.grid(row=0, column=1, sticky="nsew")
        self.wybor_gif = tk.StringVar()
        self.lista_gif = ttk.Combobox(podglad, textvariable=self.wybor_gif, state="readonly", width=24)
        self.lista_gif.pack(anchor="w")
        self.lista_gif.bind("<<ComboboxSelected>>", lambda _zdarzenie: self._pokaz_gif())
        self.obraz_gif = ttk.Label(podglad, wraplength=280)
        self.obraz_gif.pack(anchor="w", pady=(8, 0))

    def _dodaj_pola(self, grupa: ttk.Frame, pola: tuple, *, start: int = 0) -> None:
        for wiersz, (klucz, etykieta) in enumerate(pola, start=start):
            sekcja, pole = klucz.split(".")
            zmienna = tk.StringVar(value=str(self.bazowa[sekcja][pole]))
            ttk.Label(grupa, text=etykieta).grid(row=wiersz, column=0, sticky="w", padx=(0, 8), pady=2)
            if klucz in LISTY:
                kontrolka = ttk.Combobox(grupa, textvariable=zmienna, values=LISTY[klucz], state="readonly", width=12)
            else:
                kontrolka = ttk.Entry(grupa, textvariable=zmienna, width=14)
            kontrolka.grid(row=wiersz, column=1, sticky="w", pady=2)
            self.pola[klucz] = zmienna
            self.kontrolki[klucz] = kontrolka

    def _odswiez_pola(self, *_args: str) -> None:
        zalezne = (
            (self.pole_gif, self.zapis_gif.get()),
            (self.kontrolki["siec.tau"], self.pola["siec.tryb"].get() == "softmax"),
            (self.kontrolki["ewolucja.q"], self.pola["ewolucja.selekcja"].get() == "top"),
            (self.kontrolki["ewolucja.T"], self.pola["ewolucja.selekcja"].get() == "prog"),
        )
        for pole, aktywne in zalezne:
            pole.state(["!disabled" if aktywne else "disabled"])

    def _konfiguracja(self) -> dict:
        cfg = deepcopy(self.bazowa)
        for klucz, zmienna in self.pola.items():
            if self.kontrolki[klucz].instate(["disabled"]):
                continue
            sekcja, pole = klucz.split(".")
            cfg[sekcja][pole] = _wartosc(klucz, zmienna.get(), cfg[sekcja][pole])
        cfg["zapis"]["dylematy"] = self.zapis_dylematow.get()
        return cfg

    def _uruchom(self) -> None:
        if self.proces is not None:
            return
        try:
            cfg = self._konfiguracja()
            with warnings.catch_warnings(record=True) as ostrzezenia:
                waliduj_konfiguracje(cfg)
            gif = _pokolenia_gif(self.pokolenia_gif.get(), cfg["przebieg"]["pokolenia"]) if self.zapis_gif.get() else []
            nazwa = re.sub(r"[^\w-]+", "-", self.nazwa.get().strip()).strip("-_")[:40] or "przebieg"
            katalog_gui = KATALOG_REPO / "wyniki" / "gui"
            katalog_gui.mkdir(parents=True, exist_ok=True)
            znacznik = datetime.now().strftime("%Y%m%d-%H%M%S")
            katalog = Path(mkdtemp(prefix=f"{nazwa}-{znacznik}-", dir=katalog_gui))
            cfg["zapis"]["katalog"] = (katalog / "dane").relative_to(KATALOG_REPO).as_posix()
            toml = katalog / "przebieg.toml"
            _zapisz_toml(cfg, toml)

            interpreter = Path(sys.executable)
            if interpreter.name.lower() == "pythonw.exe":
                interpreter = interpreter.with_name("python.exe")
            polecenie = [str(interpreter), "-X", "utf8", "-m", "moralnosc", "przebieg", str(toml)]
            if gif:
                polecenie.extend(["--animuj-pokolenia", *map(str, gif)])
            env = {**os.environ, "PYTHONPATH": str(KATALOG_REPO / "src")}
            with (katalog / "przebieg.log").open("wb") as log:
                self.proces = subprocess.Popen(
                    polecenie, cwd=KATALOG_REPO, env=env,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
                )
        except (ValueError, OSError) as blad:
            messagebox.showerror("Nie udało się uruchomić przebiegu", str(blad), parent=self.okno)
            return

        self.katalog = katalog
        self._zatrzymaj_animacje()
        self.zakladki.tab(self.karta_wynikow, state="disabled")
        self.uruchom.state(["disabled"])
        self.wyniki.state(["!disabled"])
        self.gify.state(["disabled"])
        komunikat = f"Trwa symulacja · {katalog.name}"
        if ostrzezenia:
            komunikat += f"\n{ostrzezenia[0].message}"
        self.status.set(komunikat)
        self.okno.after(250, self._sprawdz_proces)

    def _sprawdz_proces(self) -> None:
        kod = self.proces.poll()
        if kod is None:
            self.okno.after(250, self._sprawdz_proces)
            return

        self.proces = None
        self.uruchom.state(["!disabled"])
        try:
            log = (self.katalog / "przebieg.log").read_text(encoding="utf-8", errors="replace")
        except OSError:
            log = ""
        if kod:
            self.status.set(f"Przebieg zakończył się błędem ({kod}).\nLog: {self.katalog / 'przebieg.log'}")
            messagebox.showerror("Błąd przebiegu", log[-1600:] or self.status.get(), parent=self.okno)
            return
        zakonczenie = "\n".join(wiersz for wiersz in log.splitlines() if wiersz.startswith(("Zakonczono", "Wymarcie")))
        komunikat = zakonczenie or "Zakończono przebieg."
        self.status.set(f"{komunikat}\nWyniki: {self.katalog}")
        if any((self.katalog / "dane" / "animacje").glob("*.gif")):
            self.gify.state(["!disabled"])
        self._pokaz_podsumowanie()

    def _pokaz_podsumowanie(self) -> None:
        dane = self.katalog / "dane"
        try:
            podsumowanie = podsumuj_przebieg(dane)
        except (OSError, ValueError, KeyError) as blad:
            self.status.set(f"{self.status.get()}\nNie udało się policzyć podsumowania: {blad}")
            return
        for (nazwa, wartosc, opis), tekst in zip(self.etykiety_liczb, podsumowanie.wiersze(), strict=True):
            for etykieta, napis in zip((nazwa, wartosc, opis), tekst, strict=True):
                etykieta.configure(text=napis)
        self.wymarcie.configure(text=podsumowanie.opis_wymarcia())
        self.sciezka.configure(text=f"Wyniki: {self.katalog}")
        self.zapisano.configure(text="")

        gify = sorted(plik.name for plik in (dane / "animacje").glob("*.gif"))
        self.lista_gif.configure(values=gify)
        self.lista_gif.state(["!disabled" if gify else "disabled"])
        self.wybor_gif.set(gify[-1] if gify else "")
        if gify:
            self._pokaz_gif()
        else:
            self.obraz_gif.configure(
                image="", text="Nie zapisano animacji. Zaznacz „Zapisuj animacje GIF” przed uruchomieniem.",
            )
        self.zakladki.tab(self.karta_wynikow, state="normal")
        self.zakladki.select(self.karta_wynikow)

    def _pokaz_gif(self) -> None:
        self._zatrzymaj_animacje()
        try:
            self.gif = Image.open(self.katalog / "dane" / "animacje" / self.wybor_gif.get())
        except OSError as blad:
            self.obraz_gif.configure(image="", text=f"Nie udało się wczytać GIF-a: {blad}")
            return
        self.klatki = _klatki_podgladu(self.gif)
        self._nastepna_klatka()

    def _nastepna_klatka(self) -> None:
        obraz, czas_ms = next(self.klatki)
        self.foto_gif = ImageTk.PhotoImage(obraz, master=self.okno)
        self.obraz_gif.configure(image=self.foto_gif, text="")
        self.zadanie_animacji = self.okno.after(czas_ms, self._nastepna_klatka)

    def _zatrzymaj_animacje(self) -> None:
        if self.zadanie_animacji is not None:
            self.okno.after_cancel(self.zadanie_animacji)
            self.zadanie_animacji = None
        if self.gif is not None:
            self.gif.close()
            self.gif = None

    def _zapisz_csv(self) -> None:
        cel = filedialog.askdirectory(parent=self.okno, title="Wybierz folder na pliki wyników", mustexist=True)
        if not cel:
            return
        dane, cel = self.katalog / "dane", Path(cel)
        try:
            try:
                zapisane = kopiuj_wyniki(dane, cel)
            except FileExistsError as istniejace:
                if not messagebox.askyesno(
                    "Pliki już istnieją", f"W wybranym folderze są już: {istniejace}.\nNadpisać je?", parent=self.okno,
                ):
                    return
                zapisane = kopiuj_wyniki(dane, cel, nadpisz=True)
        except (OSError, ValueError) as blad:
            messagebox.showerror("Nie udało się zapisać plików", str(blad), parent=self.okno)
            return
        self.zapisano.configure(text=f"Zapisano {', '.join(plik.name for plik in zapisane)} w: {cel}")

    def _otworz_folder(self) -> None:
        self._otworz(self.katalog)

    def _otworz_gif(self) -> None:
        sciezka = filedialog.askopenfilename(
            parent=self.okno, initialdir=self.katalog / "dane" / "animacje",
            title="Wybierz animację pokolenia", filetypes=[("Animacja GIF", "*.gif")],
        )
        if sciezka:
            self._otworz(Path(sciezka))

    def _otworz(self, sciezka: Path) -> None:
        try:
            if sys.platform == "win32":
                os.startfile(sciezka)
                return
            otwieracz = "open" if sys.platform == "darwin" else "xdg-open"
            proces = subprocess.Popen([otwieracz, str(sciezka)])
        except OSError as blad:
            messagebox.showerror("Nie udało się otworzyć pliku", str(blad), parent=self.okno)
            return

        def sprawdz_otwarcie() -> None:
            kod = proces.poll()
            if kod is None:
                self.okno.after(250, sprawdz_otwarcie)
            elif kod != 0:
                messagebox.showerror(
                    "Nie udało się otworzyć pliku", f"{otwieracz} zakończył się błędem ({kod}).\n{sciezka}",
                    parent=self.okno,
                )

        sprawdz_otwarcie()


def main() -> None:
    okno = tk.Tk()
    try:
        Formularz(okno)
    except (ValueError, OSError) as blad:
        messagebox.showerror("Błąd otwierania GUI", str(blad), parent=okno)
        okno.destroy()
        return
    okno.mainloop()


if __name__ == "__main__":
    main()
