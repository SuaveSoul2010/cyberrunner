"""Train DreamerV3 on the simulated labyrinth (sim.py) with exactly the same
settings as the real robot (train.py); only the task and run folder differ.

    ros2 run cyberrunner_dreamer train_sim --name sim_baseline
    ros2 run cyberrunner_dreamer train_sim --name sim_cpu --cpu
    ros2 run cyberrunner_dreamer train_sim --name sim_r32 --run.train_ratio 32

Any further --flags are passed through to DreamerV3 and override train.py's.
Runs land in /cyberrunner_ws/cyberrunner_logs/<name>.
"""
import argparse

import cyberrunner_dreamer  # registers cyberrunner-ros and cyberrunner-sim with Gym
from cyberrunner_dreamer.train import build_train_argv

from dreamerv3.train import main as train


def build_sim_argv(name, cpu=False, extra=()):
    argv = build_train_argv(name)
    argv[argv.index("--task") + 1] = "cyberrunner_cyberrunner-sim"
    if cpu:
        # bfloat16 is the GPU setting; on the CPU it is slow, use float32.
        argv += ["--jax.platform", "cpu", "--jax.precision", "float32"]
    return argv + list(extra)


def main(args=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default="sim_baseline")
    ap.add_argument("--cpu", action="store_true", help="run JAX on the CPU (no GPU needed)")
    a, extra = ap.parse_known_args(args)
    train(build_sim_argv(a.name, a.cpu, extra))


if __name__ == "__main__":
    main()
