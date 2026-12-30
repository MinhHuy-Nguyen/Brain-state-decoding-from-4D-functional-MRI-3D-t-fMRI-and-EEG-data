@echo off
rem Nhap dup de chay toan bo phan du lieu lon: HDFS + Cassandra + Spark. Khong can go lenh.
rem Tuong duong cac lenh trong README, muc "Chay bang Docker".
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title Do an Big Data - Chay toan bo
set "DC=docker compose -f docker-compose.bigdata.yml"

echo ============================================================
echo   CHAY TOAN BO: HDFS + Cassandra + Spark + Streaming
echo   Lan dau can mang va tai vai GB, xin de cua so nay mo.
echo ============================================================
echo.
echo [1/5] Kiem tra Docker...
if exist "scripts\windows\kiem_tra_docker.bat" goto :da_giai_nen
echo [LOI] Khong thay cac file cua project.
echo Hay GIAI NEN file zip ra mot thu muc roi nhap dup lai, khong chay truc tiep trong file zip.
pause
exit /b 1
:da_giai_nen
call scripts\windows\kiem_tra_docker.bat
if errorlevel 1 goto :loi

rem Docker co it RAM thi tu giam bo nho cua Cassandra va Spark.
set "MEM=0"
for /f %%m in ('docker info --format "{{.MemTotal}}"') do set "MEM=%%m"
set "MB=%MEM:~0,-6%"
if not defined MB set "MB=0"
echo       RAM danh cho Docker: %MB% MB
if %MB% GEQ 13000 goto :du_ram
echo       It hon 13 GB: chay che do tiet kiem RAM.
set "CASSANDRA_HEAP=1G"
set "CASSANDRA_HEAP_NEW=200M"
set "BSD_DRIVER_MEMORY=2500m"
set "BSD_SPARK_MASTER=local[2]"
if %MB% LSS 7500 echo       [CANH BAO] Duoi 7.5 GB co the khong du. Nen tat bot ung dung hoac tang RAM cho Docker.
:du_ram

rem Giu lai ket qua goc cua bao cao truoc khi lan chay nay ghi de.
if not exist "results\bigdata_goc" xcopy "results\bigdata" "results\bigdata_goc" /E /I /Q >nul

echo.
echo [2/5] Chuan bi anh Docker (lan dau khoang 10-20 phut tuy mang)...
%DC% build app
if not errorlevel 1 goto :co_anh
docker image inspect brain-state-decoding-app >nul 2>nul
if errorlevel 1 goto :loi
echo       Khong build lai duoc (co the mat mang), dung anh da co.
:co_anh

echo.
echo [3/5] Bat HDFS va Cassandra...
%DC% up -d --wait namenode datanode cassandra
if errorlevel 1 goto :loi

echo.
echo [4/5] Day du lieu len HDFS...
%DC% exec -T namenode bash /project/scripts/hdfs_put.sh data/nifti
if errorlevel 1 goto :loi
start "" "http://localhost:9870/explorer.html#/brain"

echo.
echo [5/5] Chay cac buoc: Cassandra, crawler BIDS, do thi, streaming...
echo       Mat mang thi buoc crawler tu bo qua, cac buoc khac van chay.
echo       Trong luc chay, xem Spark UI tai http://localhost:4040
%DC% run --rm --service-ports app make bigdata-all
if errorlevel 1 goto :loi

echo.
echo ============================================================
echo   XONG. Ket qua nam trong thu muc results\bigdata
echo   Ket qua goc cua bao cao duoc giu o results\bigdata_goc
echo   HDFS va Cassandra van dang chay de ban xem va demo.
echo   - Xem ket qua:         nhap dup 2_MO_DASHBOARD.bat
echo   - Tat het:             nhap dup 3_DUNG.bat
echo ============================================================
pause
exit /b 0

:loi
echo.
echo [LOI] Chua chay xong. Hay chup lai cac dong phia tren de tim nguyen nhan.
echo Thu nhap dup 3_DUNG.bat roi chay lai file nay.
pause
exit /b 1
