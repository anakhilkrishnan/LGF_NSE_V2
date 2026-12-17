# Define the library and its source files
add_library(NSE_core_lib STATIC
                domainManager.cpp
                flowField.cpp
                ifherk.cpp
                projectionWorkspace.cpp
                bodyProjection.cpp
                interfaceTracker.cpp
                InterfaceDiscretization.H
                InterfaceTracker.H
                Prolongation.H
                DomainManager.H
                FlowField.H
                IFHERK.H
                ProjectionWorkspace.H
                BodyProjection.H
                RKCoefficients.H
                SpatialDiscretization.H
                SolverConfig.H
                LgfNseOmp.H)

# Use AMReX macro for cuda compilation using CMake                
if(AMReX_GPU_BACKEND STREQUAL "CUDA")
    setup_target_for_cuda_compilation(NSE_core_lib)
endif()

# Tell CMake where the headers (like LGFCore.H) are
target_include_directories(NSE_core_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# Direct CMake to NSE_run headers, namely InitialVorticity and FreestreamVelocity
target_include_directories(NSE_core_lib PUBLIC ${PROJECT_SOURCE_DIR}/Src/NSE_run)

# Link to AMReX so the core knows about MultiFabs and MPI; the sharp-interface solve is what the
# projection with immersed bodies is built on (BodyProjection.H)
target_link_libraries(NSE_core_lib PUBLIC LGF_sharp_int_lib LGF_core_lib AMReX::amrex)