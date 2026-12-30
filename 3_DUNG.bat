@echo off
rem Nhap dup de tat HDFS, Cassandra, Spark va dashboard. Thu muc results\ va du lieu Cassandra duoc giu lai.
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title Do an Big Data - Dung

if exist "%ProgramFiles%\Docker\Docker\resources\bin\docker.exe" set "PATH=%PATH%;%ProgramFiles%\Docker\Docker\resources\bin"
docker info >nul 2>nul
if errorlevel 1 goto :khong_chay
docker compose -f docker-compose.bigdata.yml --profile "*" down --remove-orphans
if errorlevel 1 goto :loi
echo.
echo Da tat het. Lan sau nhap dup 1_CHAY_TOAN_BO.bat hoac 2_MO_DASHBOARD.bat de chay lai.
pause
exit /b 0

:khong_chay
echo Docker dang khong chay nen khong co gi de tat.
pause
exit /b 0

:loi
echo.
echo [LOI] Chua tat duoc. Mo Docker Desktop va thu lai.
pause
exit /b 1
