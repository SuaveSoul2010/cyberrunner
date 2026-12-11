# CyberRunner (personal build)

My build of [CyberRunner](https://github.com/thomasbi1/cyberrunner), a robot that
learns to play the BRIO labyrinth marble game with model-based reinforcement
learning (DreamerV3). This is a ROS 2 Humble workspace with the original code
plus my changes for my own rig.

## Original project

CyberRunner is by Thomas Bi and Raffaello D'Andrea (ETH Zurich). The upstream
code is at [thomasbi1/cyberrunner](https://github.com/thomasbi1/cyberrunner).
Hardware and setup instructions are in its [docs](http://cyberrunner.readthedocs.io/).

* [Project website](https://cyberrunner.ai) · [Video](https://youtu.be/zQMKfuWZRdA) · [Paper](https://arxiv.org/abs/2312.09906)

> T. Bi, R. D'Andrea, *Sample-Efficient Learning to Solve a Real-World Labyrinth
> Game Using Data-Augmented Model-Based Reinforcement Learning*, arXiv:2312.09906, 2023.

The bundled `dreamerv3` package is Danijar Hafner's
[DreamerV3](https://github.com/danijar/dreamerv3) (MIT license).

## What's different here

* **Simulator:** a 2D physics model of the labyrinth that stands in for the
  real gym environment, used for training and debugging without hardware
  (`cyberrunner_dreamer/sim.py`, `train_sim.py`, `sim_viewer.py`).
* Changes to state estimation (ball colour thresholds), the Dynamixel driver,
  the camera node and the training configuration for my hardware.
* Docker setup (`cyberrunner_ws/Dockerfile`, `docker_commands.sh`, `sim_viewer.sh`).
* Standalone scripts for motor calibration and testing, plus simple balancing
  controllers, in `cyberrunner_ws/`.

## Quick start

```bash
cd cyberrunner_ws
docker build -t cyberrunner_humble .
./docker_commands.sh                  # real robot (GPU, camera, motors)
./sim_viewer.sh --mode scripted       # simulator viewer, no hardware needed
```

Inside the container: `ros2 run cyberrunner_dreamer train_sim` trains in the
simulator, and `ros2 run cyberrunner_dreamer train` trains on the real robot.

## License

AGPL-3.0, the same as the original project (see [LICENSE](LICENSE)).
`dreamerv3` keeps its own MIT license.
