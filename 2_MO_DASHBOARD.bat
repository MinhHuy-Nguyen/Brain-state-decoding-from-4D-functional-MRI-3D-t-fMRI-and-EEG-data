@echo off
rem Nhap dup de mo dashboard ket qua. Dung so lieu co san trong results\, khong can chay 1_CHAY_TOAN_BO truoc.
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title Do an Big Data - Dashboard
set "DC=docker compose -f docker-compose.bigdata.yml"

echo [1/3] Kiem tra Docker...
if exist "scripts\windows\kiem_tra_docker.bat" goto :da_giai_nen
echo [LOI] Khong thay cac file cua project.
echo Hay GIAI NEN file zip ra mot thu muc roi nhap dup lai, khong chay truc tiep trong file zip.
pause
exit /b 1
:da_giai_nen
call scripts\windows\kiem_tra_docker.bat
if errorlevel 1 goto :loi

echo.
echo [2/3] Chuan bi dashboard (lan dau can mang, mat vai phut)...
%DC% build dashboard
if not errorlevel 1 goto :co_anh
docker image inspect brain-state-decoding-dashboard >nul 2>nul
if errorlevel 1 goto :loi
echo       Khong build lai duoc (co the mat mang), dung anh da co.
:co_anh

echo.
echo [3/3] Bat dashboard...
%DC% up -d --wait dashboard
if errorlevel 1 goto :loi
start "" "http://localhost:8501"

echo.
echo Dashboard dang chay tai http://localhost:8501
echo Dong cua so nay khong lam tat dashboard. Muon tat: nhap dup 3_DUNG.bat
pause
exit /b 0

:loi
echo.
echo [LOI] Chua mo duoc dashboard. Hay chup lai cac dong phia tren de tim nguyen nhan.
pause
exit /b 1
