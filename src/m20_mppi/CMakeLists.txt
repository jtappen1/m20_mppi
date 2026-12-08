cmake_minimum_required(VERSION 3.8)
project(m20_mppi)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

# Python library in m20_mppi/: config, model, reference, cost, mppi, estimator
ament_python_install_package(${PROJECT_NAME})

# Executables: add each script here as you write it (Steps 2, 3, 5 and 8)
# install(PROGRAMS
#   scripts/bench_rollout.py
#   scripts/model_check.py
#   scripts/offline_harness.py
#   scripts/mppi_node.py
#   DESTINATION lib/${PROJECT_NAME}
# )

# Launch files (Step 8)
# install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})

ament_package()
