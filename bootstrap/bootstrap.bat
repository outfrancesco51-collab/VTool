@echo off
rem VTool bootstrap (Windows, doppio click o terminale).
rem Delega a bootstrap.ps1: trova Python >= 3.11 oppure scarica
rem l'embeddable ufficiale python.org in una cartella temporanea,
rem installa requirements.txt e avvia VTool. Nessun download senza
rem conferma: usa --yes per saltarla (CI/script).
rem   bootstrap.bat --yes -- --version
rem   bootstrap.bat --yes            (avvia la web UI)
setlocal
set "PS=powershell"
where pwsh >nul 2>nul && set "PS=pwsh"
rem -ExecutionPolicy Bypass vale solo per questo processo, non cambia
rem le impostazioni di sistema.
"%PS%" -NoProfile -ExecutionPolicy Bypass -File "%~dp0bootstrap.ps1" %*
exit /b %ERRORLEVEL%
