@echo off
chcp 65001 >nul
title Mon modele d'IA pour coder
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto lancer

echo Premiere utilisation : installation automatique (10 a 20 minutes, une seule fois).
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo Python n'est pas installe. Installation en cours...
    winget install -e --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements
    echo.
    echo Python est installe. Fermez cette fenetre puis relancez Lancer.bat.
    pause
    exit /b
)

python -m venv .venv
if errorlevel 1 goto erreur
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul

where nvidia-smi >nul 2>nul
if errorlevel 1 (
    echo Pas de carte NVIDIA detectee : installation pour processeur seul.
    ".venv\Scripts\python.exe" -m pip install torch
) else (
    echo Carte NVIDIA detectee : installation de PyTorch pour GPU...
    ".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu128
    if errorlevel 1 ".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu126
    if errorlevel 1 ".venv\Scripts\python.exe" -m pip install torch
)
if errorlevel 1 goto erreur
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto erreur
echo.
".venv\Scripts\python.exe" -c "import torch; print('GPU utilisable :', 'OUI - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NON (entrainement lent)')"
echo.

:lancer
set MODELE_LANCEUR=1
set OPTION=
:boucle
".venv\Scripts\python.exe" interface.py %OPTION%
if %errorlevel%==3 (
    set OPTION=--sans-navigateur
    goto boucle
)
if %errorlevel%==4 goto boucle
exit /b

:erreur
echo.
echo L'installation a echoue. Copiez le texte ci-dessus pour obtenir de l'aide.
rmdir /s /q .venv 2>nul
pause
