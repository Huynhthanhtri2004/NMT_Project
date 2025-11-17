@echo off
REM Script để chạy ứng dụng với encoding đúng cho PyCharm
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
python main.py

