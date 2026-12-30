@echo off
rem Duoc goi tu cac file .bat o thu muc goc. Tra ve errorlevel 1 neu chua dung duoc Docker.
rem Vua cai Docker xong thi PATH cua Windows co the chua co lenh docker: them tam vao.
if exist "%ProgramFiles%\Docker\Docker\resources\bin\docker.exe" set "PATH=%PATH%;%ProgramFiles%\Docker\Docker\resources\bin"
docker --version >nul 2>nul
if not errorlevel 1 goto :co_docker
echo [LOI] May chua cai Docker Desktop. Trinh duyet se mo trang tai.
echo Cai xong, khoi dong lai may roi nhap dup lai file nay.
start "" "https://www.docker.com/products/docker-desktop/"
exit /b 1

:co_docker
docker info >nul 2>nul
if not errorlevel 1 exit /b 0
echo Docker Desktop chua mo, dang mo giup ban...
set "DD=%ProgramFiles%\Docker\Docker\Docker Desktop.exe"
if not exist "%DD%" set "DD=%LOCALAPPDATA%\Programs\DockerDesktop\Docker Desktop.exe"
if exist "%DD%" start "" "%DD%"
if not exist "%DD%" echo Khong tim thay Docker Desktop, hay tu mo Docker Desktop tu Start Menu.
set /a LAN=0

:cho_docker
set /a LAN+=1
if %LAN% GTR 60 goto :het_gio
ping -n 6 127.0.0.1 >nul
docker info >nul 2>nul
if not errorlevel 1 exit /b 0
echo   Dang cho Docker san sang... %LAN%/60
goto :cho_docker

:het_gio
echo [LOI] Docker chua san sang sau 5 phut. Mo Docker Desktop, cho den khi hien "Engine running" roi chay lai.
exit /b 1
