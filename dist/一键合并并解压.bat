@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================
echo   MusicPond 便携版 - 合并并解压
echo ========================================
echo.

if not exist "MusicPond-portable.zip.001" (
    echo [错误] 找不到 MusicPond-portable.zip.001
    echo 请确认两个分卷都在本文件夹里：
    echo    MusicPond-portable.zip.001
    echo    MusicPond-portable.zip.002
    pause
    exit /b 1
)
if not exist "MusicPond-portable.zip.002" (
    echo [错误] 找不到 MusicPond-portable.zip.002
    pause
    exit /b 1
)

echo [1/3] 正在合并分卷...
if exist "MusicPond-portable.zip" del /q "MusicPond-portable.zip"
copy /b "MusicPond-portable.zip.001" + "MusicPond-portable.zip.002" "MusicPond-portable.zip" >nul
if errorlevel 1 (
    echo [错误] 合并失败，请确认磁盘空间充足
    pause
    exit /b 1
)
echo       合并完成

echo [2/3] 正在解压...
if exist "MusicPond" rmdir /s /q "MusicPond"
tar -xf "MusicPond-portable.zip"
if errorlevel 1 (
    echo [错误] 解压失败
    echo 请手动右键 MusicPond-portable.zip 选择"全部解压缩"
    pause
    exit /b 1
)
echo       解压完成

echo [3/3] 清理临时文件...
del /q "MusicPond-portable.zip"

echo.
echo ========================================
echo   完成！程序位于：
echo   %~dp0MusicPond\MusicPond.exe
echo ========================================
echo.
echo 正在启动程序...
start "" "%~dp0MusicPond\MusicPond.exe"
pause
