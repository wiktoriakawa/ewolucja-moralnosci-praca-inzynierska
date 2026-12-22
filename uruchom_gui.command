#!/bin/sh
set -eu

cd -- "$(dirname -- "$0")"
if [ ! -x .venv/bin/python ]; then
    printf '%s\n' 'Brak srodowiska .venv. Utworz je i zainstaluj zaleznosci zgodnie z README.' >&2
    exit 1
fi

export PYTHONPATH="$PWD/src"
exec .venv/bin/python -m moralnosc.gui
