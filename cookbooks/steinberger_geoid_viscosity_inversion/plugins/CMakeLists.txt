cmake_minimum_required(VERSION 3.13.4)

find_package(Aspect 3.1.0 QUIET HINTS ${Aspect_DIR} ../ ../../ $ENV{ASPECT_DIR})

if (NOT Aspect_FOUND)
  message(FATAL_ERROR "\n"
    "Could not find an ASPECT build. Pass -DAspect_DIR=<ASPECT build directory> "
    "or set ASPECT_DIR before configuring this plugin.")
endif ()

DEAL_II_INITIALIZE_CACHED_VARIABLES()

set(TARGET "tomography_radial_viscosity")
project(${TARGET})

add_library(${TARGET} SHARED tomography_radial_viscosity.cc tomography_radial_viscosity.h)
ASPECT_SETUP_PLUGIN(${TARGET})

