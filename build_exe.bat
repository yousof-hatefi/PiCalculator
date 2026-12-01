@echo off
chcp 65001 >nul
python -m pip install -r requirements.txt pyinstaller
python -m PyInstaller --onefile --windowed --name PiCalculator ^
  --collect-all gmpy2 --copy-metadata gmpy2 --copy-metadata psutil ^
  --runtime-hook rthook_gmpy2.py ^
  --hidden-import pi_engine --hidden-import hardware pi_app.py
echo.
echo فایل اجرایی: dist\PiCalculator.exe
pause
