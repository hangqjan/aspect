cmake_minimum_required(VERSION 3.13.4)

find_package(Aspect 3.1.0 REQUIRED HINTS ${Aspect_DIR})
DEAL_II_INITIALIZE_CACHED_VARIABLES()
project(adjoint_stokes_coefficient_vjp)

add_library(adjoint_stokes_coefficient_vjp SHARED forward_assembler_check.cc)
ASPECT_SETUP_PLUGIN(adjoint_stokes_coefficient_vjp)
