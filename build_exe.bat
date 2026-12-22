@echo off
chcp 65001 >nul
cd /d "%~dp0"
python -m pip install -r requirements.txt pyinstaller
if errorlevel 1 goto :err
python -m PyInstaller --noconfirm --clean --onefile --windowed --name PiCalculator ^
  --icon "assets\pi_icon.ico" ^
  --add-data "assets;assets" ^
  --collect-all gmpy2 --copy-metadata gmpy2 --copy-metadata psutil ^
  --runtime-hook rthook_gmpy2.py ^
  --hidden-import pi_engine --hidden-import pi_math --hidden-import pi_io ^
  --hidden-import pi_checkpoint --hidden-import hardware ^
  --hidden-import app_controller --hidden-import ui_theme --hidden-import ui_widgets ^
  --hidden-import ui_services ^
  --exclude-module pi_gpu --exclude-module cupy --exclude-module cupy_backends ^
  --exclude-module cupyx --exclude-module cuda --exclude-module cuda_bindings ^
  --exclude-module numpy ^
  pi_app.py
if errorlevel 1 goto :err
echo.
echo فایل اجرایی ساخته شد: dist\PiCalculator.exe
pause
exit /b 0
:err
echo.
echo ساخت فایل اجرایی ناموفق بود.
pause
exit /b 1
