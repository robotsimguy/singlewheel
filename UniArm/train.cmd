@echo off
rem Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
rem All rights reserved.
rem
rem SPDX-License-Identifier: BSD-3-Clause
setlocal
pushd "%~dp0.." || exit /b 1
call "%USERPROFILE%\miniconda3\condabin\conda.bat" activate singlewheel
if errorlevel 1 goto finish
set PYTHONUTF8=1
if not exist UniArm\assets\uniarm_locked.usdc (
    uv run --no-project --python "%CONDA_PREFIX%\python.exe" python UniArm\build_robot.py
    if errorlevel 1 goto finish
)
uv run --no-project --python "%CONDA_PREFIX%\python.exe" python -u scripts\reinforcement_learning\train.py --task Isaac-UniArm-Velocity-Flat-v0 %*
:finish
set "train_result=%errorlevel%"
popd
exit /b %train_result%
