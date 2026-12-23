#define MyAppName "Flashback"
#define MyAppVersion "0.6"
#define MyAppPublisher "Ait kheddache"
#define MyAppURL "https://github.com/chemce/Flashback"
#define MyAppExeName "Flashback.exe"

[Setup]
AppId={{8F9E4A2C-6B1D-4C7A-9E3B-2D5F7A1C8E04}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName=C:\Flashback
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist_installer
OutputBaseFilename=Flashback_Setup_v0.6
SetupIconFile=flashback.ico
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\{#MyAppExeName}

[Languages]
Name: "french"; MessagesFile: "compiler:Languages\French.isl"

[Tasks]
Name: "desktopicon"; Description: "Créer un raccourci sur le Bureau"; GroupDescription: "Icônes supplémentaires :"

[Files]
Source: "..\build_pyinstaller\dist\Flashback\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\extension\*"; DestDir: "{app}\extension"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\extension_firefox\*"; DestDir: "{app}\extension_firefox"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\build_engine\*"; DestDir: "{app}\engine"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "flashback.ico"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\flashback.ico"
Name: "{group}\Dossier de l'extension Chrome"; Filename: "{app}\extension"
Name: "{group}\Désinstaller {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\flashback.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Lancer {#MyAppName}"; Flags: nowait postinstall skipifsilent

[Code]
procedure OpenChromeExtensionsGuide();
var
  ExtDir: string;
  GuideHtml: string;
  ChromePath: string;
  ResultCode: Integer;
begin
  ExtDir := ExpandConstant('{app}\extension');
  GuideHtml := ExtDir + '\install_guide.html';

  ShellExec('open', 'explorer.exe', '"' + ExtDir + '"', '', SW_SHOWNORMAL, ewNoWait, ResultCode);

  ChromePath := ExpandConstant('{pf}\Google\Chrome\Application\chrome.exe');
  if not FileExists(ChromePath) then
    ChromePath := ExpandConstant('{pf32}\Google\Chrome\Application\chrome.exe');
  if not FileExists(ChromePath) then
    ChromePath := ExpandConstant('{localappdata}\Google\Chrome\Application\chrome.exe');

  if FileExists(ChromePath) then
    ShellExec('open', ChromePath, '"' + GuideHtml + '"', '', SW_SHOWNORMAL, ewNoWait, ResultCode)
  else
    ShellExec('open', GuideHtml, '', '', SW_SHOWNORMAL, ewNoWait, ResultCode);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and (not WizardSilent) then
    OpenChromeExtensionsGuide();
end;
