@echo off
setlocal
set IMAGE_NAME=aquasage-uie:latest
set PORT=8000
set TAR_PATH=aquasage-uie.tar

where docker >nul 2>nul
if errorlevel 1 (
  echo Docker is required. Install Docker Desktop first.
  exit /b 1
)

docker image inspect %IMAGE_NAME% >nul 2>nul
if errorlevel 1 (
  if exist %TAR_PATH% (
    docker load -i %TAR_PATH%
  ) else (
    docker build -t %IMAGE_NAME% .
  )
)

if not exist weights mkdir weights
if not exist backend\results mkdir backend\results

docker run --rm -it --name aquasage-uie -p %PORT%:8000 -v "%cd%\weights:/app/weights" -v "%cd%\backend\results:/app/backend/results" %IMAGE_NAME%
endlocal
