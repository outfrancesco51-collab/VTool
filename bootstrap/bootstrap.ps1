# VTool bootstrap (Windows): avvia VTool anche senza Python installato.
#
#   .\bootstrap\bootstrap.ps1 [--yes] [--keep-temp] [--temp-dir DIR]
#                             [--python-url URL --python-sha256 HEX]
#                             [-- <argomenti VTool...>]
#   .\bootstrap\bootstrap.bat --yes --version     (stessa cosa, doppio click ok)
#
# Come funziona, in una cartella temporanea (%TEMP%\VTool-bootstrap-<guid>):
#   1. Se trova un Python >= 3.11 (py launcher o PATH) crea li' un venv.
#   2. Altrimenti scarica il pacchetto "embeddable" ufficiale da python.org
#      (zip, niente installazione/registro/PATH) e get-pip.py da PyPA.
#      L'embeddable non contiene il modulo venv: la cartella temporanea
#      stessa fa da ambiente isolato (site-packages locale via ._pth).
#   3. Installa requirements.txt con pip, poi esegue: python -m vtool <args>
#      (default senza argomenti: web, UI su http://127.0.0.1:8765).
#   4. A fine esecuzione rimuove la cartella temporanea, salvo --keep-temp
#      o --temp-dir esplicita (mai cancellata automaticamente).
#
# NESSUN download silenzioso: prima mostra il piano (URL, checksum, cartella)
# e chiede conferma; --yes la salta (per CI/script). Variabili d'ambiente
# equivalenti: VTOOL_BOOTSTRAP_PYTHON_URL, VTOOL_BOOTSTRAP_PYTHON_SHA256,
# VTOOL_BOOTSTRAP_PYTHON_MD5, VTOOL_BOOTSTRAP_GETPIP_URL,
# VTOOL_BOOTSTRAP_GETPIP_SHA256, VTOOL_ROOT.
# Un URL Python personalizzato richiede obbligatoriamente il suo checksum.

$ErrorActionPreference = "Stop"
try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 } catch {}

# --- Argomenti (stile --flag, uguale a .bat/.sh) ---------------------------
$Yes = $false; $KeepTemp = $false; $TempDir = $null
$PythonUrl = $env:VTOOL_BOOTSTRAP_PYTHON_URL
$PythonSha256 = $env:VTOOL_BOOTSTRAP_PYTHON_SHA256
$PythonMd5 = $env:VTOOL_BOOTSTRAP_PYTHON_MD5
$GetPipUrl = $env:VTOOL_BOOTSTRAP_GETPIP_URL
$GetPipSha256 = $env:VTOOL_BOOTSTRAP_GETPIP_SHA256
$VToolArgs = @()
$i = 0
while ($i -lt $args.Count) {
    switch -Regex ($args[$i]) {
        '^(--yes|-Yes|-y)$'        { $Yes = $true; $i++ }
        '^(--keep-temp|-KeepTemp)$' { $KeepTemp = $true; $i++ }
        '^--temp-dir$'             { $TempDir = $args[++$i]; $i++ }
        '^--python-url$'           { $PythonUrl = $args[++$i]; $i++ }
        '^--python-sha256$'        { $PythonSha256 = $args[++$i]; $i++ }
        '^--python-md5$'           { $PythonMd5 = $args[++$i]; $i++ }
        '^--get-pip-url$'          { $GetPipUrl = $args[++$i]; $i++ }
        '^--get-pip-sha256$'       { $GetPipSha256 = $args[++$i]; $i++ }
        '^--help$' {
            Write-Host "Uso: bootstrap.ps1 [--yes] [--keep-temp] [--temp-dir DIR] [-- <args VTool>]"
            Write-Host "Esempi: bootstrap.ps1 --yes -- --version | bootstrap.ps1 --yes (avvia web UI)"
            exit 0
        }
        '^--$' { $i++; while ($i -lt $args.Count) { $VToolArgs += $args[$i]; $i++ } }
        default { while ($i -lt $args.Count) { $VToolArgs += $args[$i]; $i++ } }
    }
}
if ($VToolArgs.Count -eq 0) { $VToolArgs = @("web") }

# --- Root del repo ----------------------------------------------------------
$Root = if ($env:VTOOL_ROOT) { $env:VTOOL_ROOT } else { Split-Path -Parent $PSScriptRoot }
if (!(Test-Path (Join-Path $Root "requirements.txt")) -or
    !(Test-Path (Join-Path $Root "vtool"))) {
    throw "Root VTool non trovata in '$Root' (servono requirements.txt e vtool\). " +
          "Esegui lo script dalla copia del repo o imposta VTOOL_ROOT."
}
$Root = (Resolve-Path $Root).Path

# --- Default ufficiali ------------------------------------------------------
# Python 3.12.9 embeddable amd64 da python.org. python.org pubblica per
# questo file solo l'MD5 (pagina release 3.12.9): lo verifichiamo e in piu'
# accettiamo uno SHA256 fornito dall'utente (--python-sha256), che se
# presente sostituisce l'MD5. Su Windows ARM64 gira in emulazione x64.
$DefaultPythonUrl = "https://www.python.org/ftp/python/3.12.9/python-3.12.9-embed-amd64.zip"
$DefaultPythonMd5 = "f34996cc1f44c98729ef6ce92d05e41c"
if (!$PythonUrl) { $PythonUrl = $DefaultPythonUrl; if (!$PythonMd5) { $PythonMd5 = $DefaultPythonMd5 } }
if (!$GetPipUrl) { $GetPipUrl = "https://bootstrap.pypa.io/get-pip.py" }

# --- Cerca un Python esistente >= 3.11 --------------------------------------
function Test-Python([string]$Exe, [string[]]$Prefix) {
    try {
        $out = & $Exe @Prefix -c "import sys;print('%d.%d'%sys.version_info[:2])" 2>$null
        if ($LASTEXITCODE -ne 0 -or !$out) { return $null }
        $v = [version]($out | Select-Object -First 1)
        if ($v -ge [version]"3.11") { return $v }
    } catch {}
    return $null
}
$Found = $null
# Hashtable, non array annidati: PowerShell appiattisce @(@(...),@(...))
# e un Prefix vuoto sparirebbe.
$candidates = @(
    @{ Exe = "py";      Prefix = @("-3.12") },
    @{ Exe = "py";      Prefix = @("-3.11") },
    @{ Exe = "py";      Prefix = @("-3") },
    @{ Exe = "python";  Prefix = @() },
    @{ Exe = "python3"; Prefix = @() }
)
foreach ($cand in $candidates) {
    if (Get-Command $cand.Exe -ErrorAction SilentlyContinue) {
        $prefix = @($cand.Prefix)
        $v = Test-Python $cand.Exe $prefix
        if ($v) { $Found = @{ Exe = $cand.Exe; Prefix = $prefix; Version = $v }; break }
    }
}

# --- Cartella temporanea ----------------------------------------------------
$OwnTemp = $false
if ($TempDir) {
    New-Item -ItemType Directory -Force $TempDir | Out-Null
    $Work = (Resolve-Path $TempDir).Path
} else {
    $Work = Join-Path ([IO.Path]::GetTempPath()) ("VTool-bootstrap-" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force $Work | Out-Null
    $OwnTemp = $true
}

function Confirm-Plan([string[]]$Lines) {
    Write-Host ""
    $Lines | ForEach-Object { Write-Host "  $_" }
    if ($Yes) { Write-Host "  (--yes: conferma saltata)"; return }
    try { $answer = Read-Host "Procedo con i download sopra? [y/N]" }
    catch { throw "Sessione non interattiva: rilancia con --yes per confermare i download." }
    if ($answer -notmatch '^(y|yes|s|si)$') { throw "Annullato dall'utente: nessun download effettuato." }
}

function Get-Verified([string]$Url, [string]$Dest, [string]$Sha256, [string]$Md5) {
    Write-Host "Scarico $Url"
    Invoke-WebRequest -Uri $Url -OutFile $Dest -UseBasicParsing
    if ($Sha256) {
        $actual = (Get-FileHash $Dest -Algorithm SHA256).Hash
        if ($actual -ine $Sha256) { throw "SHA256 non corrisponde per $Url`n  atteso: $Sha256`n  ottenuto: $actual" }
        Write-Host "SHA256 verificato."
    } elseif ($Md5) {
        $actual = (Get-FileHash $Dest -Algorithm MD5).Hash
        if ($actual -ine $Md5) { throw "MD5 non corrisponde per $Url`n  atteso: $Md5`n  ottenuto: $actual" }
        Write-Host "MD5 ufficiale python.org verificato (fornisci --python-sha256 per uno SHA256)."
    } else {
        throw "Nessun checksum per $Url: fornisci --python-sha256 (o --python-md5)."
    }
}

$exitCode = 1
try {
    if ($Found) {
        Confirm-Plan @(
            "Python trovato: $($Found.Exe) $($Found.Prefix -join ' ') ($($Found.Version))",
            "Creo un venv temporaneo in: $Work\venv",
            "Scarico le dipendenze di requirements.txt da PyPI (pip).",
            "Poi avvio: python -m vtool $($VToolArgs -join ' ')"
        )
        $prefix = @($Found.Prefix)
        & $Found.Exe @prefix -m venv (Join-Path $Work "venv")
        if ($LASTEXITCODE -ne 0) { throw "Creazione venv fallita." }
        $Py = Join-Path $Work "venv\Scripts\python.exe"
    } else {
        Confirm-Plan @(
            "Nessun Python >= 3.11 trovato: uso l'embeddable ufficiale, senza installarlo.",
            "Scarico: $PythonUrl",
            "Checksum: $(if ($PythonSha256) { "SHA256 $PythonSha256" } else { "MD5 $PythonMd5 (python.org)" })",
            "Scarico: $GetPipUrl (PyPA, per pip)",
            "Estraggo tutto in: $Work\python  (ambiente isolato temporaneo)",
            "Scarico le dipendenze di requirements.txt da PyPI (pip).",
            "Poi avvio: python -m vtool $($VToolArgs -join ' ')"
        )
        $zip = Join-Path $Work "python-embed.zip"
        Get-Verified $PythonUrl $zip $PythonSha256 $PythonMd5
        $PyDir = Join-Path $Work "python"
        Expand-Archive -Path $zip -DestinationPath $PyDir -Force
        $Py = Join-Path $PyDir "python.exe"
        if (!(Test-Path $Py)) { throw "python.exe non trovato nello zip embeddable estratto." }
        # Abilita site-packages locale: l'embeddable parte isolato e il file
        # python3xx._pth decide sys.path. Aggiungiamo site-packages, la root
        # del repo (per -m vtool) e 'import site'.
        $pth = Get-ChildItem $PyDir -Filter "*._pth" | Select-Object -First 1
        if ($pth) {
            $lines = @(Get-Content $pth.FullName | ForEach-Object {
                if ($_ -match '^\s*#\s*import site\s*$') { "import site" } else { $_ }
            })
            foreach ($extra in @("Lib\site-packages", $Root)) {
                if ($lines -notcontains $extra) { $lines += $extra }
            }
            if ($lines -notcontains "import site") { $lines += "import site" }
            # UTF-8 senza BOM (Set-Content -Encoding UTF8 su PS 5.1 mette
            # il BOM, che romperebbe la prima riga del ._pth; ASCII
            # rovinerebbe path con caratteri non ASCII).
            [IO.File]::WriteAllLines($pth.FullName, [string[]]$lines,
                                     (New-Object Text.UTF8Encoding($false)))
        }
        New-Item -ItemType Directory -Force (Join-Path $PyDir "Lib\site-packages") | Out-Null
        $getPip = Join-Path $Work "get-pip.py"
        if ($GetPipSha256) { Get-Verified $GetPipUrl $getPip $GetPipSha256 $null }
        else {
            Write-Host "Scarico $GetPipUrl (nessuno SHA256 fornito: --get-pip-sha256 per verificarlo)"
            Invoke-WebRequest -Uri $GetPipUrl -OutFile $getPip -UseBasicParsing
        }
        & $Py $getPip --no-warn-script-location --disable-pip-version-check
        if ($LASTEXITCODE -ne 0) { throw "Installazione pip (get-pip.py) fallita." }
    }

    & $Py -m pip install --disable-pip-version-check -r (Join-Path $Root "requirements.txt")
    if ($LASTEXITCODE -ne 0) { throw "pip install -r requirements.txt fallito." }

    Push-Location $Root
    try {
        & $Py -m vtool @VToolArgs
        $exitCode = $LASTEXITCODE
    } finally { Pop-Location }
} finally {
    if ($OwnTemp -and !$KeepTemp) {
        Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
        Write-Host "Cartella temporanea rimossa: $Work"
    } else {
        Write-Host "Ambiente temporaneo conservato in: $Work"
    }
}
exit $exitCode
