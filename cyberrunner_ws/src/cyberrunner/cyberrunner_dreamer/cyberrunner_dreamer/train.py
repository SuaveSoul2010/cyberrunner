import rclpy
import cyberrunner_dreamer  # Registers cyberrunner-ros-v0 with Gym
from cyberrunner_dreamer.env import MAX_EPISODE_STEPS

from dreamerv3.train import main as train


# Fresh run after fixing the float image input, the ball/sticker confusion and
# the single-miss episode termination. The old run ("robust_2_small", in the
# container at /root/cyberrunner_logs) was trained on unscaled images.
# Logs live in the mounted workspace so they survive the container.
# "run_20261129" was collected at 29 Hz in daylight; this run uses the desk
# lamp (camera at 60 Hz) with lamp-tuned detection, so the dynamics differ.
def build_train_argv(date_str="run_20261129_vel5"):
    return [
        "--configs",
        "cyberrunner",
        "small",

        "--task",
        "cyberrunner_cyberrunner-ros",

        "--logdir",
        "/cyberrunner_ws/cyberrunner_logs/" + date_str,

        "--replay_size",
        "2e5",

        "--run.script",
        "train",

        # Episode time limit; must match the env's MAX_EPISODE_STEPS.
        "--wrapper.length",
        str(MAX_EPISODE_STEPS),

        "--envs.parallel",
        "none",

        "--run.train_ratio",
        "64",

        "--run.save_every",
        "20",

        "--run.log_every",
        "10",

        "--batch_size",
        "4",

        "--batch_length",
        "32",

        "--jax.precision",
        "bfloat16",

        "--rssm.deter",
        "512",

        "--rssm.units",
        "512",

        "--encoder.mlp_layers",
        "2",

        "--encoder.mlp_units",
        "512",

        "--encoder.cnn_depth",
        "32",

        "--decoder.mlp_layers",
        "2",

        "--decoder.mlp_units",
        "512",

        "--decoder.cnn_depth",
        "32",

        "--reward_head.layers",
        "3",

        "--reward_head.units",
        "512",

        "--cont_head.layers",
        "3",

        "--cont_head.units",
        "512",

        "--actor.layers",
        "3",

        "--actor.units",
        "512",

        "--critic.layers",
        "3",

        "--critic.units",
        "512",

        "--jax.policy_devices",
        "0",

        "--jax.train_devices",
        "0",
    ]


def main(args=None):
    rclpy.init(args=args)

    argv = build_train_argv()

    try:
        train(argv)
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
