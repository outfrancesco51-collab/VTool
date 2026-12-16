param([string]$InstallDir="C:\VTool",[switch]$NoShortcut)
$ErrorActionPreference="Stop"
New-Item -ItemType Directory -Force $InstallDir | Out-Null
$src=Join-Path $PSScriptRoot "..\dist\VTool.exe"
if(!(Test-Path $src)){$src=Join-Path $PSScriptRoot "VTool.exe"}
Copy-Item $src (Join-Path $InstallDir "VTool.exe") -Force
if(!$NoShortcut){$s=(New-Object -ComObject WScript.Shell).CreateShortcut("$env:USERPROFILE\Desktop\VTool.lnk");$s.TargetPath=Join-Path $InstallDir "VTool.exe";$s.Save()}
$userPath=[Environment]::GetEnvironmentVariable("Path","User")
if(($userPath -split ";") -notcontains $InstallDir){
  [Environment]::SetEnvironmentVariable("Path",($userPath.TrimEnd(";")+";"+$InstallDir),"User")
  $env:Path += ";$InstallDir"; Write-Host "PATH utente aggiornato: $InstallDir"
}
Write-Host "VTool 6.5.0.58 installato in $InstallDir"
