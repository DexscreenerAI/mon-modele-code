#!/bin/sh
# Linux / Mac : installe tout au premier lancement, puis ouvre le menu.
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
    echo "Première utilisation : installation automatique…"
    python3 -m venv .venv && .venv/bin/pip install -q --upgrade pip \
        && .venv/bin/pip install -r requirements.txt || { rm -rf .venv; exit 1; }
fi
exec .venv/bin/python interface.py
