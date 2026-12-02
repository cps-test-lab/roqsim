"""``roqsim rosbag`` -- a ROS 2 bag of what the simulator published in a run, from its recording.

python -m pydoc roqsim_ros_messages.export
"""

from __future__ import annotations

from roqsim.commands import tool

rosbag = tool("roqsim_ros_messages.export", "rosbag")
