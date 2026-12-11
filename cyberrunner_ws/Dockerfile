FROM ros:humble

ENV DEBIAN_FRONTEND=noninteractive

# Basic system tools and Python dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    python3-pip \
    python3-dev \
    python3-opencv \
    python3-scipy \
    && rm -rf /var/lib/apt/lists/*

# Workspace
WORKDIR /cyberrunner_ws

# Copy source code
COPY src /cyberrunner_ws/src

# Install ROS dependencies declared in package.xml files
RUN apt-get update && \
    /bin/bash -c \
    "source /opt/ros/humble/setup.bash && \
     rosdep install \
       --from-paths /cyberrunner_ws/src \
       --ignore-src \
       --rosdistro humble \
       -r \
       -y" && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies
RUN pip3 install --upgrade pip wheel "setuptools<66"

RUN pip3 install dynamixel-sdk

# Install DreamerV3 Python dependencies
RUN pip3 install \
    -r /cyberrunner_ws/src/cyberrunner/dreamerv3/requirements.txt

# Replace CPU-only JAX with CUDA-enabled JAX
RUN pip3 install --upgrade "jax[cuda12]"

# Install DreamerV3
RUN pip3 install \
    -e /cyberrunner_ws/src/cyberrunner/dreamerv3

# Build ROS workspace
RUN /bin/bash -c \
    "source /opt/ros/humble/setup.bash && \
     colcon build --symlink-install"

# Automatically source ROS and workspace
RUN echo 'source /opt/ros/humble/setup.bash' >> /root/.bashrc && \
    echo 'source /cyberrunner_ws/install/setup.bash' >> /root/.bashrc

CMD ["/bin/bash"]