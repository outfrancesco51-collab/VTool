# Installazione manuale di fallback (senza Inno Setup):
# copia dist\VTool.exe (o .\VTool.exe accanto a questo script) in
# C:\VTool, crea il collegamento sul Desktop e aggiunge la cartella
# al PATH utente. Uso: .\installer\install.ps1 [-InstallDir D:\VTool] [-NoShortcut]
param([string]$InstallDir = "C:\VTool", [switch]$NoShortcut)
$ErrorActionPreference = "Stop"

$src = Join-Path $PSScriptRoot "..\dist\VTool.exe"
if (!(Test-Path $src)) { $src = Join-Path $PSScriptRoot "VTool.exe" }
if (!(Test-Path $src)) {
    throw "VTool.exe non trovato (cercato in ..\dist\ e accanto allo script). " +
          "Scarica VTool-windows-x64.exe dalla release o compila con PyInstaller."
}

New-Item -ItemType Directory -Force $InstallDir | Out-Null
Copy-Item $src (Join-Path $InstallDir "VTool.exe") -Force

if (!$NoShortcut) {
    # GetFolderPath gestisce anche il Desktop reindirizzato su OneDrive.
    $desktop = [Environment]::GetFolderPath("Desktop")
    $s = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $desktop "VTool.lnk"))
    $s.TargetPath = Join-Path $InstallDir "VTool.exe"
    $s.WorkingDirectory = $InstallDir
    $s.Save()
}

$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ([string]::IsNullOrWhiteSpace($userPath)) { $userPath = "" }
if (($userPath -split ";") -notcontains $InstallDir) {
    $newPath = if ($userPath) { $userPath.TrimEnd(";") + ";" + $InstallDir } else { $InstallDir }
    [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
    $env:Path += ";$InstallDir"
    Write-Host "PATH utente aggiornato: $InstallDir (nuovi terminali)"
}
Write-Host "VTool 6.5.0.58 installato in $InstallDir"
