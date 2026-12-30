# Instalacja i pierwsze uruchomienie

Potrzebny jest Python 3.12 lub nowszy, Git oraz dostęp do repozytorium. Jeśli masz
starszą wersję Pythona lub nie masz go wcale, zainstaluj wersję 3.12 lub nowszą
i otwórz ponownie terminal.

## Pobranie kodu

W terminalu przejdź do katalogu, w którym chcesz umieścić projekt, i wykonaj
poniższe polecenia. Wszystkie dalsze polecenia wykonuj w pobranym katalogu.

```text
git clone https://github.com/wiktoriakawa/ewolucja-moralnosci-praca-inzynierska.git
cd ewolucja-moralnosci-praca-inzynierska
```

Wybierz instrukcję dla swojego systemu. Polecenie z `tkinter` otwiera okno
testowe. Zamknij je przed wykonaniem kolejnych poleceń.

## Windows (PowerShell)

```powershell
python --version
python -m tkinter
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
& $py -m pytest -q tests analiza
& $py -m moralnosc przebieg konfiguracje/pilotaz/P1_z101.toml
& $py -m moralnosc.gui
```

## Linux i macOS (terminal)

```bash
python3 --version
python3 -m tkinter
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export PYTHONPATH=src
.venv/bin/python -m pytest -q tests analiza
.venv/bin/python -m moralnosc przebieg konfiguracje/pilotaz/P1_z101.toml
.venv/bin/python -m moralnosc.gui
```

Jeśli brakuje Tkintera, na Windowsie i macOS użyj instalatora z
[python.org](https://www.python.org/downloads/) z obsługą Tcl/Tk.
Na Linuksie doinstaluj pakiet Tkinter dla używanej wersji Pythona zgodnie
z instrukcją dystrybucji. Po zmianie Pythona utwórz środowisko `.venv` od nowa.
Jeśli `python3` na macOS wskazuje starszą wersję mimo instalacji nowszej,
użyj jej jawnie, np. `python3.14 -m venv .venv` (oraz `python3.14 -m tkinter`).

Próbny przebieg obejmuje jedno pokolenie i kończy się komunikatem
`Zakonczono przebieg na pokoleniu 0.`. Wyniki znajdziesz w `wyniki/P1_z101/`.
Ostatnie polecenie otwiera okno programu.
