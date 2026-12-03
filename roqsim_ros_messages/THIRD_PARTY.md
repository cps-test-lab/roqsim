# Third-party material

`src/roqsim_ros_messages/definitions.py` holds the ROS 2 Jazzy message definitions of the types
this package writes, with their comments left out:

| Definitions | Source | Licence |
|---|---|---|
| `std_msgs`, `geometry_msgs`, `sensor_msgs`, `nav_msgs`, `trajectory_msgs`, `diagnostic_msgs` | ros2/common_interfaces | Apache-2.0 |
| `tf2_msgs` | ros2/geometry2 | BSD-3-Clause |
| `rosgraph_msgs`, `builtin_interfaces` | ros2/rcl_interfaces | Apache-2.0 |

`src/roqsim_ros_messages/rvl.py` is an independent implementation of the RVL depth codec of
ros-perception/image_transport_plugins (BSD-3-Clause); see its module docstring.
