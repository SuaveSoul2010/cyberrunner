#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
rm -rf build install log

source /opt/ros/humble/setup.bash

colcon build --symlink-install \
  --cmake-args \
  -DPYTHON_EXECUTABLE=/usr/bin/python3 \
  -DPYTHON_INCLUDE_DIR=/usr/include/python3.10 \
  -DPYTHON_LIBRARY=/usr/lib/x86_64-linux-gnu/libpython3.10.so
