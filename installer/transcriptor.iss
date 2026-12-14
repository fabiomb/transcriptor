; Instalador de Transcriptor (Inno Setup 6)
; Compilar:  ISCC.exe /DVersion=0.4.0 installer\transcriptor.iss
; Requiere haber generado antes dist\Transcriptor con PyInstaller.

#ifndef Version
  #define Version "0.0.0"
#endif

[Setup]
AppId={{8F3C2A51-7B4E-4C1D-9E8A-2F6B5D3C1A90}
AppName=Transcriptor
AppVersion={#Version}
AppVerName=Transcriptor {#Version}
AppPublisher=fabiomb
AppPublisherURL=https://github.com/fabiomb/transcriptor
AppSupportURL=https://github.com/fabiomb/transcriptor/issues
AppUpdatesURL=https://github.com/fabiomb/transcriptor/releases
DefaultDirName={autopf}\Transcriptor
DefaultGroupName=Transcriptor
DisableProgramGroupPage=yes
; Instalación por usuario (sin administrador); se puede elegir "para todos" en el asistente.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\dist
OutputBaseFilename=Transcriptor-{#Version}-setup
SetupIconFile=..\assets\transcriptor.ico
UninstallDisplayIcon={app}\Transcriptor.exe
UninstallDisplayName=Transcriptor {#Version}
VersionInfoVersion={#Version}
Compression=lzma2/max
SolidCompression=yes
; Comprimir en un proceso aparte de 64 bits (evita "Out of memory" del compilador de 32 bits).
LZMAUseSeparateProcess=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
WizardStyle=modern
CloseApplications=yes

[Languages]
Name: "es"; MessagesFile: "compiler:Languages\Spanish.isl"
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\Transcriptor\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
; Al actualizar, borrar las librerías de la versión anterior para no mezclar versiones.
Type: filesandordirs; Name: "{app}\_internal"

[Icons]
Name: "{autoprograms}\Transcriptor"; Filename: "{app}\Transcriptor.exe"
Name: "{autodesktop}\Transcriptor"; Filename: "{app}\Transcriptor.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Transcriptor.exe"; Description: "{cm:LaunchProgram,Transcriptor}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\_internal"

[Code]
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Datos: String;
begin
  if CurUninstallStep = usPostUninstall then
  begin
    Datos := ExpandConstant('{localappdata}\Transcriptor');
    if DirExists(Datos) and (not UninstallSilent) then
      if MsgBox('¿Eliminar también los modelos descargados y la configuración?' + #13#10 + Datos,
                mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
        DelTree(Datos, True, True, True);
  end;
end;
