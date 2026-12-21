cmake_minimum_required(VERSION 3.20)
project(vkshare VERSION 0.1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(GNUInstallDirs)

option(VKSHARE_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(VKSHARE_SANITIZE)
    if(NOT CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "VKSHARE_SANITIZE requires GCC or Clang")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=address,undefined)
endif()

# Locate the Vulkan loader on common Linux layouts (Debian/Ubuntu multiarch,
# Fedora/Arch/SteamOS, conda-forge) even when only libvulkan.so.1 is installed.
set(VKSHARE_LIB_HINTS
    "$ENV{CONDA_PREFIX}/lib"
    /usr/local/lib /usr/lib /usr/lib64
    /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu
)
if(CMAKE_LIBRARY_ARCHITECTURE)
    list(APPEND VKSHARE_LIB_HINTS "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}")
endif()
if(NOT Vulkan_LIBRARY)
    find_library(Vulkan_LIBRARY
        NAMES vulkan vulkan-1
        HINTS ${VKSHARE_LIB_HINTS}
    )
    if(NOT Vulkan_LIBRARY)
        find_file(Vulkan_LIBRARY
            NAMES libvulkan.so.1 libvulkan.so
            HINTS ${VKSHARE_LIB_HINTS}
        )
    endif()
endif()
find_package(Vulkan REQUIRED)

add_library(vkshare SHARED src/vkshare.c)
target_include_directories(vkshare
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(vkshare PUBLIC Vulkan::Vulkan)
target_compile_definitions(vkshare PRIVATE VKSHARE_BUILDING)
set_target_properties(vkshare PROPERTIES
    C_VISIBILITY_PRESET hidden
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(vkshare PRIVATE -Wall -Wextra)
endif()

install(TARGETS vkshare
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(FILES include/vkshare.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

option(VKSHARE_BUILD_TESTS "Build vkshare tests" ON)
if(VKSHARE_BUILD_TESTS)
    enable_testing()
    add_executable(vkshare_test tests/test_vkshare.c)
    target_link_libraries(vkshare_test PRIVATE vkshare Vulkan::Vulkan)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(vkshare_test PRIVATE -Wall -Wextra)
        # Conda cross-toolchains link executables against an older glibc sysroot
        # while libvulkan.so.1 is the host loader; resolve loader symbols at runtime.
        if(UNIX AND NOT APPLE)
            target_link_options(vkshare_test PRIVATE "-Wl,--allow-shlib-undefined")
        endif()
    endif()
    add_test(NAME vkshare_test COMMAND vkshare_test)
    add_test(NAME vkshare_ipc_test COMMAND vkshare_test --ipc)
    add_test(NAME vkshare_timeline_test COMMAND vkshare_test --timeline)

    option(VKSHARE_BUILD_GBM_DEMO "Build the optional GBM DMA-BUF import demo" ON)
    if(VKSHARE_BUILD_GBM_DEMO)
        find_library(VKSHARE_GBM_LIBRARY
            NAMES gbm libgbm.so.1
            HINTS ${VKSHARE_LIB_HINTS}
        )
        if(VKSHARE_GBM_LIBRARY)
            add_executable(vkshare_gbm_demo examples/vkshare_gbm_demo.c)
            target_link_libraries(vkshare_gbm_demo PRIVATE vkshare Vulkan::Vulkan ${VKSHARE_GBM_LIBRARY})
            if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
                target_compile_options(vkshare_gbm_demo PRIVATE -Wall -Wextra)
                if(UNIX AND NOT APPLE)
                    target_link_options(vkshare_gbm_demo PRIVATE "-Wl,--allow-shlib-undefined")
                endif()
            endif()
            add_test(NAME vkshare_gbm_demo COMMAND vkshare_gbm_demo)
        endif()
    endif()
endif()
