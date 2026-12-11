#!/usr/bin/env bash
WS="$(cd "$(dirname "$0")" && pwd)"
xhost +SI:localuser:root

docker run -it \
    --gpus all \
    --name cyberrunner_container \
    --network host \
    --privileged \
    -e DISPLAY=$DISPLAY \
    -e QT_X11_NO_MITSHM=1 \
    -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    -v "$WS":/cyberrunner_ws \
    cyberrunner_humble

# Inside the container, to disable the camera's auto white balance:
# v4l2-ctl -d /dev/video0 -c white_balance_automatic=0
