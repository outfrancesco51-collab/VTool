#define MyAppName "VTool"
#define MyAppVersion "6.5.0.58"
#define MyAppPublisher "outfrancesco51-collab"
#define MyAppExeName "VTool.exe"
[Setup]
; AppId deve essere un GUID esadecimale valido: il precedente valore
; conteneva "VTOOL65057" (lettere oltre la F) e Inno Setup lo rifiutava.
; NON cambiarlo piu': identifica l'app per upgrade/disinstallazione.
AppId={{8F3A2B10-6C5D-4E57-9A01-650570000001}}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName=C:\VTool
DisableDirPage=no
UsePreviousAppDir=yes
DefaultGroupName=VTool
DisableProgramGroupPage=no
OutputDir=..\dist-installer
OutputBaseFilename=VTool-Setup-6.5.0.58
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=admin
ChangesEnvironment=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\{#MyAppExeName}
; Prerequisiti compilazione: dist\VTool.exe (PyInstaller, installer/VTool.spec)
; e assets\icon.ico (python tools/make_icon.py, richiede Pillow).
; La CI li genera entrambi prima di chiamare ISCC.
SetupIconFile=..\assets\icon.ico
[Languages]
Name: "italian"; MessagesFile: "compiler:Languages\Italian.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"
[Tasks]
Name: "desktopicon"; Description: "Crea collegamento sul Desktop"; GroupDescription: "Collegamenti:"
Name: "startmenu"; Description: "Crea collegamento nel menu Start"; GroupDescription: "Collegamenti:"
[Files]
Source: "..\dist\VTool.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
[Icons]
Name: "{group}\VTool"; Filename: "{app}\{#MyAppExeName}"; Tasks: startmenu
Name: "{group}\Disinstalla VTool"; Filename: "{uninstallexe}"; Tasks: startmenu
Name: "{autodesktop}\VTool"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon
[Registry]
; Aggiunge C:\VTool (cartella scelta) al PATH di sistema, senza duplicati.
Root: HKLM; Subkey: "SYSTEM\CurrentControlSet\Control\Session Manager\Environment"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}"; Check: NeedsAddPath(ExpandConstant('{app}'))
[Code]
function NeedsAddPath(Param: string): Boolean;
var OrigPath: string;
begin
  if not RegQueryStringValue(HKEY_LOCAL_MACHINE,
    'SYSTEM\CurrentControlSet\Control\Session Manager\Environment',
    'Path', OrigPath) then begin Result := True; exit; end;
  Result := Pos(';' + Uppercase(Param) + ';',
    ';' + Uppercase(OrigPath) + ';') = 0;
end;
[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Avvia VTool"; Flags: nowait postinstall skipifsilent
