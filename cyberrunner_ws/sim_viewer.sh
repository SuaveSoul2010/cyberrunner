#!/usr/bin/env bash
# Launch the CyberRunner simulator viewer in a temporary container (no GPU
# needed). All arguments go to the viewer, e.g.:
#   ./sim_viewer.sh                                  # manual control (arrow keys)
#   ./sim_viewer.sh --mode scripted
#   ./sim_viewer.sh --mode policy --logdir /cyberrunner_ws/cyberrunner_logs/run_20261129_vel5
#   ./sim_viewer.sh --mode replay --logdir /cyberrunner_ws/cyberrunner_logs/run_20261129_vel5
# Inside the usual container you can instead run:
#   ros2 run cyberrunner_dreamer sim_viewer [args]
set -e
WS="$(cd "$(dirname "$0")" && pwd)"
xhost +SI:localuser:root >/dev/null
docker run --rm $([ -t 0 ] && echo -it) \
    -e DISPLAY="$DISPLAY" -e QT_X11_NO_MITSHM=1 \
    -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    -v "$WS":/cyberrunner_ws \
    cyberrunner_humble \
    bash -c 'source /opt/ros/humble/setup.bash && source /cyberrunner_ws/install/setup.bash && cd /tmp && \
             ros2 run cyberrunner_dreamer sim_viewer "$@" 2> >(grep -v -iE "cuda|xla_bridge|plugin|oneDNN|absl|accessibility" >&2)' \
    sim_viewer "$@"
