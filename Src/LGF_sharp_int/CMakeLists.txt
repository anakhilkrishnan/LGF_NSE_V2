# the sharp-interface Poisson solve: geometry of the interfaces, jump corrections and the solve for
# the surface source strength. The free-space solve itself stays in LGF_core
add_library(LGF_sharp_int_lib STATIC
    SharpInterfaceTypes.H
    SharpInterfaceConfig.H
    LevelSetSampling.H
    SparseRows.H
    sparseRows.cpp
    SurfaceFit.H
    surfaceFit.cpp
    InterfaceGeometry.H
    interfaceGeometry.cpp
    SharpInterfaceUtils.H
    sharpInterfaceUtils.cpp
    JumpCorrection.H
    InterfaceVector.H
    VolumeSolver.H
    volumeSolver.cpp
    SharpInterfacePoisson.H
    sharpInterfacePoisson.cpp
)

if(AMReX_GPU_BACKEND STREQUAL "CUDA")
    setup_target_for_cuda_compilation(LGF_sharp_int_lib)
endif()

# InterfaceReinit.H (the closest point and the interpolant of psi) lives in NSE_core, header only
target_include_directories(LGF_sharp_int_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
                                                    ${PROJECT_SOURCE_DIR}/Src/NSE_core)

target_link_libraries(LGF_sharp_int_lib PUBLIC LGF_core_lib AMReX::amrex)
