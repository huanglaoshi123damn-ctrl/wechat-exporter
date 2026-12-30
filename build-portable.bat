@echo off
setlocal
cd /d "%~dp0"

set "PY=%~dp0.venv\Scripts\python.exe"
set "DIST="
set "PIP_MIRROR=https://pypi.tuna.tsinghua.edu.cn/simple"
set "NPM_MIRROR=https://registry.npmmirror.com"

rem INTERNAL_TEST=1 packages the current workspace data/config for trusted testers.
rem Leave it 0 for a clean package without local chat data or secrets.
if not defined INTERNAL_TEST set "INTERNAL_TEST=0"

echo ============================================
echo   WeChat Exporter - Portable Build
echo ============================================
echo.

rem ---------- 1. Python virtual environment ----------
if not exist "%PY%" (
  echo [1/6] Creating virtual environment...
  python -m venv .venv
  if errorlevel 1 goto :fail
) else (
  echo [1/6] Python virtual environment found
)

echo       Installing / checking Python dependencies...
"%PY%" -m pip install -q -r requirements.txt -i %PIP_MIRROR%
if errorlevel 1 goto :fail

"%PY%" -c "import PyInstaller" >nul 2>nul
if errorlevel 1 (
  echo       Installing PyInstaller...
  "%PY%" -m pip install -q pyinstaller -i %PIP_MIRROR%
  if errorlevel 1 goto :fail
)

rem ---------- 2. Build frontend ----------
echo [2/6] Building frontend...
where npm >nul 2>nul
if errorlevel 1 (
  if not exist "webui\dist\index.html" (
    echo [ERROR] Node.js not found and webui\dist is missing. Cannot build.
    goto :fail
  )
  echo [WARN] npm not found, using existing webui\dist
) else (
  pushd webui
  if not exist "node_modules" (
    echo       Installing frontend dependencies...
    call npm install --registry=%NPM_MIRROR%
    if errorlevel 1 (
      popd
      goto :fail
    )
  )
  call npm run build
  if errorlevel 1 (
    popd
    goto :fail
  )
  popd
)

rem ---------- 3. Bundle FFmpeg ----------
echo [3/6] Preparing bundled FFmpeg...
if exist "packaging\ffmpeg\ffmpeg.exe" (
  echo       Bundled FFmpeg already staged
) else (
  set "FFSRC="
  where ffmpeg > "%TEMP%\wce_ff.txt" 2>nul
  for /f "delims=" %%P in ('type "%TEMP%\wce_ff.txt" 2^>nul') do if not defined FFSRC set "FFSRC=%%~dpP"
  del "%TEMP%\wce_ff.txt" >nul 2>nul
  if defined FFSRC (
    echo       Bundling FFmpeg from "%FFSRC%"
    if not exist "packaging\ffmpeg" mkdir "packaging\ffmpeg"
    copy /Y "%FFSRC%ffmpeg.exe" "packaging\ffmpeg\" >nul
    if exist "%FFSRC%ffprobe.exe" copy /Y "%FFSRC%ffprobe.exe" "packaging\ffmpeg\" >nul
    if exist "%FFSRC%..\LICENSE" copy /Y "%FFSRC%..\LICENSE" "packaging\ffmpeg\LICENSE.txt" >nul
    if exist "packaging\ffmpeg\LICENSE.txt" if not exist "packaging\licenses\GPLv3.txt" copy /Y "packaging\ffmpeg\LICENSE.txt" "packaging\licenses\GPLv3.txt" >nul
  ) else (
    echo [WARN] ffmpeg not found in PATH; the package will NOT include FFmpeg.
    echo        Put ffmpeg.exe / ffprobe.exe into packaging\ffmpeg and rebuild.
  )
)

rem ---------- 4. Clean old build output ----------
echo [4/6] Cleaning old build output and runtime snapshots...
rem Never carry data/media/keys from a previous package into a new build.
rem The packaged app must prepare the current PC from the original WeChat data.
set "BACKUP=%~dp0dist_runtime_backup"
if exist "%BACKUP%" rmdir /s /q "%BACKUP%"
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist
if exist dist (
  echo [ERROR] dist folder is in use. Close the running app and run this script again.
  goto :fail
)

rem ---------- 5. PyInstaller ----------
echo [5/6] Packaging (about 3-10 minutes)...
"%PY%" -m PyInstaller packaging\app.spec --noconfirm --clean
if errorlevel 1 goto :fail

rem ---------- 6. Extra files ----------
echo [6/6] Copying usage and license files...
for /d %%D in ("dist\*") do set "DIST=%%~fD"
if not defined DIST goto :fail

rem Do not restore any data snapshot here. The first run must execute:
rem original WeChat directory -> extract keys -> decrypt all message/media DBs.
if exist "%DIST%\data" rmdir /s /q "%DIST%\data"
if exist "%DIST%\media" rmdir /s /q "%DIST%\media"
if exist "%DIST%\exports" rmdir /s /q "%DIST%\exports"

if "%INTERNAL_TEST%"=="1" (
  echo       Internal test build: writing portable config only; no chat data is copied.
  "%PY%" -c "import json; from pathlib import Path; src=Path('config.json'); c=json.loads(src.read_text(encoding='utf-8')) if src.exists() else {}; c['wechat_root']=''; c['data_dir']='data'; c['media_dir']='media'; c['export_dir']='exports'; c['ffmpeg']='ffmpeg'; c['last_account']=''; Path(r'%DIST%/config.json').write_text(json.dumps(c,ensure_ascii=False,indent=2)+chr(10),encoding='utf-8')"
  if errorlevel 1 goto :fail
) else (
  rem Clean/release package has no machine-specific paths or secrets.
  if exist "%DIST%\config.json" del /q "%DIST%\config.json"
)

copy /Y "docs\USAGE.md" "%DIST%\USAGE.md" >nul
copy /Y "LICENSE" "%DIST%\LICENSE.txt" >nul
copy /Y "NOTICE.md" "%DIST%\NOTICE.md" >nul

rem ---------- third-party licenses ----------
if exist "packaging\licenses" (
  echo       Copying third-party licenses...
  mkdir "%DIST%\licenses" >nul 2>nul
  copy /Y "packaging\licenses\*" "%DIST%\licenses\" >nul
)

echo.
echo ============================================
echo   Build complete
echo   Output: %DIST%
echo.
echo   Copy the whole folder above to another PC and
echo   double-click the exe to run.
echo   Target: Windows 10/11 with WebView2 runtime.
echo   FFmpeg is bundled in _internal\ffmpeg (auto-added to PATH at startup).
if "%INTERNAL_TEST%"=="1" echo   Internal test: config only; first run re-prepares data from this PC's WeChat.
echo ============================================
echo.

if not defined NO_OPEN if exist "%DIST%" explorer "%DIST%"
if not defined NO_PAUSE pause
exit /b 0

:fail
echo.
echo [FAILED] Build did not finish. Check the messages above.
echo.
if not defined NO_PAUSE pause
exit /b 1
