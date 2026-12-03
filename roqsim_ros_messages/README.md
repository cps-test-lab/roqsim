# roqsim_ros_messages

roqsim's ROS 2 messages without ROS installed. It holds what the ROS 2 bridge and an offline
writer of the same messages share:

- `typemap`: the table from roqsim's neutral types (`roqsim.types`) to ROS 2 messages, and the
  converters both ways. The bridge fills `rclpy` messages with them; an export fills the ROS-free
  messages of `msg`.
- `msg`: ROS 2 messages as plain objects made from their definitions, and CDR, the bytes a ROS 2
  publisher writes.
- `ros_messages`, `image_codec`, `rvl`: the fields of the sensor messages, and the compressed image
  codecs (JPEG and PNG colour, PNG and RVL depth).

Nothing here imports ROS. The message definitions it writes are ROS 2 Jazzy's (`THIRD_PARTY.md`).
