cmake_minimum_required(VERSION 3.18)
project(P2Finite VERSION 1.0.0 LANGUAGES CXX)
include(GNUInstallDirs)
add_library(p2_finite SHARED src/optics.cpp src/tracker.cpp src/canon.cpp)
add_library(P2Finite::p2_finite ALIAS p2_finite)
target_compile_features(p2_finite PUBLIC cxx_std_17)
# The library contains the SHA-256 of its source. check_canon.py compares it with the files.
file(GLOB sources CONFIGURE_DEPENDS CMakeLists.txt include/*.h include/*.hpp src/*.hpp src/*.cpp src/*.inc)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${sources})
set(all "")
foreach(name IN LISTS sources)
    file(READ "${name}" text)
    string(APPEND all "${text}")
endforeach()
string(REPLACE "\r" "" all "${all}")
string(SHA256 source_sha256 "${all}")
target_compile_definitions(p2_finite PRIVATE P2F_BUILD P2F_SOURCE_SHA256="${source_sha256}")
target_include_directories(p2_finite PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(p2_finite PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
if(MSVC)
    target_compile_options(p2_finite PRIVATE /W4)
    # The C++ runtime is inside the DLL, so that it runs on a PC without Visual Studio.
    set_target_properties(p2_finite PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
else()
    target_compile_options(p2_finite PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(SKBUILD)
    install(TARGETS p2_finite
        RUNTIME DESTINATION p2_finite_native
        LIBRARY DESTINATION p2_finite_native
        ARCHIVE DESTINATION p2_finite_native EXCLUDE_FROM_ALL)
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../Script/p2_finite_native.py"
            DESTINATION p2_finite_native RENAME __init__.py)
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../Script/canon_native.py"
            DESTINATION p2_finite_native RENAME canon.py)
    return()
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(p2_finite_contract tests/contract.cpp)
    target_link_libraries(p2_finite_contract PRIVATE P2Finite::p2_finite)
    add_test(NAME p2_finite_contract COMMAND p2_finite_contract)
endif()

install(TARGETS p2_finite EXPORT P2FiniteTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT P2FiniteTargets FILE P2FiniteConfig.cmake NAMESPACE P2Finite::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/P2Finite)
include(CMakePackageConfigHelpers)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/P2FiniteConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/P2FiniteConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/P2Finite)
