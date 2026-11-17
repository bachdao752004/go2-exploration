import os
from glob import glob

from setuptools import setup

package_name = "interface"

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
    description="Sub-goal splitter and outcome monitor between ARiADNE+ and REASAN",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "subgoal_splitter = interface.subgoal_splitter_node:main",
            "outcome_monitor = interface.outcome_monitor_node:main",
            "run_logger = interface.run_logger_node:main",
        ],
    },
)
