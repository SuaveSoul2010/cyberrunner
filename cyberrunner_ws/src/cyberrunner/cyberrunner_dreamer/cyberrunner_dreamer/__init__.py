from gym.envs.registration import register


register(
    id="cyberrunner-ros",
    entry_point="cyberrunner_dreamer.env:CyberrunnerGym",
    # max_episode_steps=6000,
)

# Simulated labyrinth (sim.py): same spaces, reward and termination as the
# real env, physics instead of ROS.
register(
    id="cyberrunner-sim",
    entry_point="cyberrunner_dreamer.sim:CyberrunnerSimGym",
)

# register(
#    id='cyberrunner-ros-v1',
#    entry_point='cyberrunner_dreamer.env:CyberrunnerGymV2',
#    #max_episode_steps=6000,
# )
