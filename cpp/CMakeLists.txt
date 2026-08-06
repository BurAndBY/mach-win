cmake_minimum_required(VERSION 3.24)
project(mach1_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(MACH1_DAWN_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/vendor/dawn" CACHE PATH "Standalone Dawn SDK")
find_package(Dawn CONFIG REQUIRED PATHS "${MACH1_DAWN_ROOT}/lib/cmake/Dawn" NO_DEFAULT_PATH)
set(MACH1_WEBGPU_LIBRARY dawn::webgpu_dawn)
set(MACH1_WEBGPU_DLL "${MACH1_DAWN_ROOT}/bin/webgpu_dawn.dll")
add_compile_definitions(MACH1_USE_DAWN=1)

add_executable(mach1-wgpu-smoke
    src/main.cpp
    src/webgpu_context.cpp
)
target_include_directories(mach1-wgpu-smoke PRIVATE src "${WGPU_INCLUDE_DIR}")
target_link_libraries(mach1-wgpu-smoke PRIVATE ${MACH1_WEBGPU_LIBRARY})

add_executable(mach1-inspect
    src/inspect.cpp
    src/safetensors.cpp
)
target_include_directories(mach1-inspect PRIVATE src "${CMAKE_CURRENT_SOURCE_DIR}/vendor")

add_executable(mach1-compile-shaders
    src/compile_shaders.cpp
    src/gpu_resources.cpp
    src/webgpu_context.cpp
)
target_include_directories(mach1-compile-shaders PRIVATE src "${WGPU_INCLUDE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/vendor")
target_link_libraries(mach1-compile-shaders PRIVATE ${MACH1_WEBGPU_LIBRARY})

add_executable(mach1-load-model
    src/load_model.cpp
    src/inference.cpp
    src/model.cpp
    src/codec.cpp
    src/safetensors.cpp
    src/gpu_resources.cpp
    src/webgpu_context.cpp
)
target_include_directories(mach1-load-model PRIVATE src "${WGPU_INCLUDE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/vendor")
target_link_libraries(mach1-load-model PRIVATE ${MACH1_WEBGPU_LIBRARY})

add_executable(mach1-tokenize src/tokenizer_test.cpp src/tokenizer.cpp)
target_include_directories(mach1-tokenize PRIVATE src "${CMAKE_CURRENT_SOURCE_DIR}/vendor")

add_executable(mach1-chat
    src/chat.cpp src/inference.cpp src/model.cpp src/tokenizer.cpp src/codec.cpp
    src/safetensors.cpp src/gpu_resources.cpp src/webgpu_context.cpp
)
target_include_directories(mach1-chat PRIVATE src "${WGPU_INCLUDE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/vendor")
target_link_libraries(mach1-chat PRIVATE ${MACH1_WEBGPU_LIBRARY})

add_executable(mach1-api-engine
    src/api_engine.cpp src/inference.cpp src/model.cpp src/tokenizer.cpp src/codec.cpp
    src/safetensors.cpp src/gpu_resources.cpp src/webgpu_context.cpp
)
target_include_directories(mach1-api-engine PRIVATE src "${WGPU_INCLUDE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/vendor")
target_link_libraries(mach1-api-engine PRIVATE ${MACH1_WEBGPU_LIBRARY})
if(WIN32)
    target_link_libraries(mach1-api-engine PRIVATE ws2_32)
endif()

if(WIN32)
    if(MACH1_WEBGPU_BACKEND STREQUAL "dawn")
        find_file(MACH1_D3DCOMPILER_DLL d3dcompiler_47.dll
            PATHS "$ENV{WindowsSdkDir}/Redist/D3D/x64" "C:/Program Files (x86)/Windows Kits/10/Redist/D3D/x64"
            REQUIRED NO_DEFAULT_PATH)
    endif()
    foreach(target mach1-wgpu-smoke mach1-compile-shaders mach1-load-model mach1-chat mach1-api-engine)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${MACH1_WEBGPU_DLL}"
                "$<TARGET_FILE_DIR:${target}>"
        )
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${MACH1_D3DCOMPILER_DLL}"
                "$<TARGET_FILE_DIR:${target}>"
        )
    endforeach()
endif()
