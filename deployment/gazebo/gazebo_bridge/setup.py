import os
from glob import glob

from setuptools import setup

package_name = "gazebo_bridge"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="bach",
    description="Glue between the rl_sar Go2 in Gazebo and the REASAN + ARiADNE+ stack",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "cloud_relay = gazebo_bridge.cloud_relay_node:main",
            "cmd_gate = gazebo_bridge.cmd_gate_node:main",
            "go2_bringup = gazebo_bridge.go2_bringup_node:main",
            "path_recorder = gazebo_bridge.path_recorder_node:main",
            "video_recorder = gazebo_bridge.video_recorder_node:main",
        ],
    },
)
