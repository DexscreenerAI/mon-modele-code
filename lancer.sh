#!/bin/sh
# Linux / Mac : installe tout au premier lancement, puis ouvre le menu.
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
    echo "Première utilisation : installation automatique…"
    python3 -m venv .venv && .venv/bin/pip install -q --upgrade pip \
        && .venv/bin/pip install -r requirements.txt || { rm -rf .venv; exit 1; }
fi
export MODELE_LANCEUR=1
option=""
while :; do
    .venv/bin/python interface.py $option
    code=$?
    case $code in
        3) option="--sans-navigateur" ;;   # redémarrage après mise à jour
        4) ;;                              # mise à jour installée au démarrage
        *) exit $code ;;
    esac
done
