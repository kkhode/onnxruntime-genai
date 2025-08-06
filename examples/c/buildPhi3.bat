echo "------------ Script initiatialization ------------"
set BUILD_FOLDER_PATH=C:\onnxruntime-genai-dev-tools\build_tools\BuildArtifacts-20250624_145252
set OPENVINO_PATH=%BUILD_FOLDER_PATH%\openvino
set ONE_TIME_SETUPS="True"
set BUILD_ORT="True"
set ORT_PATH=%BUILD_FOLDER_PATH%\onnxruntime
set ORT_BUILD_PATH=%BUILD_FOLDER_PATH%\onnxruntime-install
set BUILD_ORT_GENAI="True"
set ORT_GENAI_PATH=%BUILD_FOLDER_PATH%\onnxruntime-genai
set GENAIINTERFACES_PATH=%BUILD_FOLDER_PATH%\genai-interfaces

IF %ONE_TIME_SETUPS%=="True" (
    echo "------------ One-time setups ------------"
    cd %BUILD_FOLDER_PATH%
    python -m venv build_env
    call "build_env\Scripts\activate"
    git clone --branch stateful_fixes https://github.com/RyanMetcalfeInt8/onnxruntime.git
    git checkout 91ffc0377e5b2333beb0af7ac74f4292014f3154
    cd %ORT_PATH%
    pip install -r requirements.txt || exit /b 1
    pip install requests cmake || exit /b 1
    git clone --branch v1.0 https://github.com/kkhode/onnxruntime-genai.git
)

echo "------------ Creating/Loading virtualenv ------------"
cd %BUILD_FOLDER_PATH%
call "build_env\Scripts\activate"

echo "------------ Setting up OpenVINO environment ------------"
call %OPENVINO_PATH%\setupvars.bat || exit /b 1


IF %BUILD_ORT%=="True" (
    echo "------------ Building ORTGenAI Prerequisites i.e. ORT ------------"
    cd %ORT_PATH%
    call build.bat --build --update --config RelWithDebInfo --build_dir .\build --use_openvino --build_shared_lib --cmake_extra_defines CMAKE_TLS_VERIFY=OFF --parallel --skip_tests --build_wheel || exit /b 1
    cd build\RelWithDebInfo
    cmake -DCMAKE_INSTALL_PREFIX=%ORT_BUILD_PATH% -DCMAKE_INSTALL_CONFIG_NAME=RelWithDebInfo -P cmake_install.cmake
    cd %ORT_BUILD_PATH%\bin
    move * ..\lib\.
    cd  %ORT_BUILD_PATH%\include\onnxruntime
    move * ..\.
)

IF %BUILD_ORT_GENAI%=="True" (
    echo "------------ Syncing example headers to ORT GenAI headers ------------"
    cd %ORT_GENAI_PATH%
    @REM copy /y examples\c\include\ort_genai.h src\ort_genai.h
    @REM copy /y examples\c\include\ort_genai_c.h src\ort_genai_c.h

    echo "------------ Syncing GenAI interface, ORT GenAI & example headers ------------"
    cd %ORT_GENAI_PATH%
    del /s /q .\src\pipelines\
    mkdir .\src\pipelines\
    copy %GENAIINTERFACES_PATH%\include\pipelines\* .\src\pipelines\
    del /s /q .\examples\c\include\pipelines\
    mkdir .\examples\c\include\pipelines\
    copy %GENAIINTERFACES_PATH%\include\pipelines\* .\examples\c\include\pipelines\
    copy /y src\ort_genai.h examples\c\include\ort_genai.h
    copy /y src\ort_genai_c.h examples\c\include\ort_genai_c.h

    echo "------------ Building onnxruntime-genai ------------"
    cd %ORT_GENAI_PATH%
    python build.py --config RelWithDebInfo --parallel --skip_tests --ort_home %ORT_BUILD_PATH% || exit /b 1
)

echo "------------ Building onnxruntime-genai Phi3 C samples ------------"
cd %ORT_GENAI_PATH%
copy /y %ORT_BUILD_PATH%\include\* examples\c\include
copy /y %ORT_BUILD_PATH%\lib\* examples\c\lib
copy /y build\Windows\RelWithDebInfo\RelWithDebInfo\onnxruntime-genai.lib examples\c\lib\.
copy /y build\Windows\RelWithDebInfo\RelWithDebInfo\onnxruntime-genai.dll examples\c\lib\.
cd examples/c
mkdir build
cd build
cmake -DPHI3=ON -DPHI3_QA=ON ..
cmake --build . --config RelWithDebInfo
