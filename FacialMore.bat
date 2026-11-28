@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0pc"
title Facial More

set "HOSTFILE=%~dp0pc\last_host.txt"
set "PHONE=192.168.50.5"
if exist "%HOSTFILE%" set /p PHONE=<"%HOSTFILE%"

:menu
cls
echo ==========================================
echo   Facial More
echo ==========================================
echo   폰 주소: %PHONE%
echo.
echo   1. 뷰어 열기 (얼굴 점 + 블렌드셰이프 확인)
echo   2. Hub 실행 (Blender / Unity로 전송)
echo   3. 혀 학습용 촬영
echo   4. 혀 모델 학습
echo   5. 폰 주소 바꾸기 (Wi-Fi)
echo   6. USB로 연결하기
echo   0. 종료
echo.
set "CHOICE="
set /p CHOICE=번호를 입력하세요: 
if "%CHOICE%"=="1" goto view
if "%CHOICE%"=="2" goto hub
if "%CHOICE%"=="3" goto capture
if "%CHOICE%"=="4" goto train
if "%CHOICE%"=="5" goto address
if "%CHOICE%"=="6" goto usb
if "%CHOICE%"=="0" goto end
goto menu

:view
echo.
echo 뷰어를 엽니다. R: 녹화, Esc: 닫기
python -m facialmore --host %PHONE% view
goto pause

:hub
echo.
echo Hub를 실행합니다. 멈추려면 Ctrl+C 를 누르세요.
python -m facialmore --host %PHONE% hub
goto pause

:capture
echo.
echo 촬영 창을 엽니다. 입 영상이 보이면 스페이스바로 시작하세요.
python -m facialmore --host %PHONE% tongue-capture
goto pause

:train
echo.
python -m facialmore tongue-train
goto pause

:address
echo.
echo 폰 앱 화면에 표시된 주소에서 앞부분만 입력하세요. 예: 192.168.50.5
set "NEWHOST="
set /p NEWHOST=폰 주소: 
if "%NEWHOST%"=="" goto menu
set "PHONE=%NEWHOST%"
>"%HOSTFILE%" echo %PHONE%
goto menu

:usb
echo.
set "ADB=%USERPROFILE%\Android\platform-tools\adb.exe"
if not exist "%ADB%" set "ADB=adb"
"%ADB%" forward tcp:39540 tcp:39540
if errorlevel 1 goto usbfail
set "PHONE=127.0.0.1"
>"%HOSTFILE%" echo %PHONE%
echo USB로 연결했습니다. 케이블을 뽑으면 5번으로 Wi-Fi 주소를 다시 입력하세요.
goto pause

:usbfail
echo USB 연결에 실패했습니다. 케이블과 폰의 USB 디버깅 허용을 확인하세요.
goto pause

:pause
echo.
pause
goto menu

:end
endlocal
