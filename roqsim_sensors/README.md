# roqsim_sensors

Generic, robot-family-agnostic sensor plugins for [roqsim](../README.md): a robot doesn't need
to be a mobile base or an arm to carry a lidar or a camera, so these live in their own sibling
package rather than `roqsim_mobile`/`roqsim_manipulation`. ROS-free; ROS coupling lives in
`roqsim_ros_bridge`.

## Plugins

| plugin | role |
|--------|------|
| `lidar` | 2D lidar via `raycast.cast` (no GL). Declares a `scan` (`LaserScan`) output endpoint. |
| `livox_mid360` | Livox Mid-360 3D lidar via `raycast.cast` (no GL). Casts a spherical ray grid over the device's 360°×59° (−7°..+52°) FoV and declares a `cloud` (`PointCloud2`) output endpoint. Sibling of `lidar` (point cloud, not planar scan). Bundled with the standalone `mid360` mount below. Uniform-grid sampling approximates the device's non-repetitive scan pattern — a documented substrate limit. |
| `seyond_robin_w1g` | Seyond Robin W1G forward-facing solid-state 3D lidar via `raycast.cast` (no GL). A thin subclass of `livox_mid360` for a **bounded** FoV: azimuth is a −60°..+60° band with inclusive endpoints (not a wrapping 360° sweep, `AZIMUTH_WRAPS = False`), elevation −59.8°..+15.1°, boresight +x; declares a `cloud` (`PointCloud2`) endpoint on `iv_points`, the topic Seyond's ROS driver publishes by default. The field is measured from the device's ROS driver (120°×74.9°, looking down), the grid has its 192 lines at the datasheet's emitted rate (667×192; lower `horizontal_rays` for a cheaper cast), and like the driver it drops rays that hit nothing, at 10 Hz; the range is the datasheet's (0.1–70 m). Uniform-grid sampling approximates the device's proprietary scan pattern/point rate — a documented substrate limit. Bundled with the standalone `robin_w1g` mount below. |
| `oakd_camera` | OAK-D Pro RGB-D camera, drawn through the render service (MuJoCo's renderer unless the world names another). Declares `image`, `depth`, and a `camera_info` for each stream; depth in `32FC1` metres or `16UC1` millimetres (`depth_encoding`). Bundled with the `oakd_pro` device model below, which `roqsim_mobile`'s `turtlebot4.manifest.yaml` mounts. |
| `realsense_d435` | Intel RealSense D435(i) colour stream, plus an **opt-in** depth image (`depth: true`) and `PointCloud2` (`points: true`, implies depth). Declares `image`/`camera_info` and, when enabled, `depth`/`points` output endpoints, topic/frame naming following `realsense-ros` (`camera/depth/image_rect_raw`, `camera/depth/color/points`). The cloud is reprojected into the ROS optical frame; it is opt-in because a 640×480 frame is up to 307k points. Depth is `32FC1` metres unless `depth_encoding: 16UC1` asks for the driver's own millimetres. Bundled with the `realsense_d435` model below, or attach one to your own robot's MJCF (the `open_manipulator_x` arm ships an eye-in-hand one). |
| `realsense_d415` | Intel RealSense D415 colour stream (RGB only). Same renderer as `realsense_d435`; a separate plugin/model so a robot carrying a real D415 is faithful. Bundled with the `realsense_d415` model below. |
| `realsense_d455` | Intel RealSense D455 colour stream, plus the same **opt-in** depth/`PointCloud2` path as `realsense_d435` (which it subclasses, with the D455's own 0.6–6 m clip range). A separate plugin/model so a robot carrying a real D455 is faithful — the D455 is the wide-FOV, longer-range member (87°×62° colour, 95 mm stereo baseline, 0.6–6 m range). Bundled with the `realsense_d455` model below. |
| `zivid` | Zivid 3 XL250 industrial structured-light 3D camera, drawn through the render service. RGB-D (a `depth_camera` sibling of `oakd_camera`): declares `image`, `depth`, and a `camera_info` per stream, standing in for the sensor's coloured point cloud. Datasheet defaults: 39° square FOV, ~5 Hz (250–1500 ms typical 3D capture), depth clipped to the 1.3–5 m working range; topic/frame naming approximates `zivid-ros`. Bundled with the standalone `zivid` mount below. |
| `spot_body_camera` | One body camera station of a Boston Dynamics Spot (a projected-IR stereo pair with a fisheye imager), on the topics, frames and QoS the `spot_ros2` driver publishes: `camera/<station>/image` (`mono8`, or `bgr8` for colour bodies) and `camera_info` stamped `<station>_fisheye`, `depth/<station>/image` (`16UC1` millimetres) stamped `<station>`, and `depth_registered/<station>/image` in the fisheye image, each with its `camera_info`, reliable + transient_local, 15 Hz. Rendered as a pinhole with `D = 0`, which is what the driver's `camera_info` states of the real images. Bundled with the `spot_body_camera` device model below, which `roqsim_quadruped`'s `spot.manifest.yaml` mounts five times. |
| `spawn_sensor` | Attach a standalone sensor MJCF (mesh + camera/site) at a fixed mount pose — the robot-free analogue of `spawn_robot`/`spawn_arm` for a sensor that isn't carried by anything (an overhead camera, a mast lidar). Pulls in the model's default capture plugin from its `<model>.manifest.yaml` manifest, e.g. `{model: realsense_d435}` brings in the `realsense_d435` plugin. |
| `fiducial_marker` | Add an ArUco/AprilTag fiducial to the scene as a flat, non-colliding geom so cameras render it and a detector can decode it. The marker image is generated at build time with OpenCV (`cv2.aruco`, one dep covers both families) and injected as raw texture data. Fixed placement at `pose`: free-standing, or welded to a robot body (`attach_to` + `prefix`) with `pose` in its frame. Needs the optional `markers` extra: `pip install 'roqsim_sensors[markers]'`. |
| `force_torque` | Six-axis force/torque sensor at a site — the one sensor here that reports **contact force** rather than geometry, which is the whole measurement for a contact-rich manipulation task (insertion, polishing, compliant assembly). Adds MuJoCo's `<force>`/`<torque>` pair on a site (yielding to a vendor MJCF that already ships one), reports the wrench in the `sensor`, `base` or `world` frame, and publishes both a `wrench` (`WrenchStamped`) endpoint and a `WrenchReader` on the blackboard under `ft:<label>` (the entry's `name:`, else `force_torque`) for in-process controllers. **Where the sensor cuts matters**: a site sensor measures the wrench transmitted *through* that site from its children, so the tool must hang below it — a tool attached above the site reads identically zero. |
| `gnss` | GNSS receiver: a body's world position as a WGS84 fix (`NavSatFix`) against a required `datum`, with white noise plus a slowly drifting bias and a `denied` switch, so GNSS denial is a first-class experiment factor. Family-agnostic: an outdoor wheeled base wants it as much as an aircraft. Also publishes an in-process handle at `gnss:<robot>` that a flight-stack bridge (`roqsim_aerial`'s `px4_sitl`) reads for its `HIL_GPS`. |
| `sensor_coverage_probe` | Report the **sensor coverage** of a world (a world-YAML toggle for the `coverage` subpackage below). Computes once at `configure` how much of the room / which objects the world's sensors observe, and by how many (0..N), then writes an agent-digestible `report.json` + a render, in a run only (a render or a check of the world writes nothing). `sensors: auto` evaluates every MuJoCo camera; give an explicit list for lidars/Livox. Rendering needs a GL backend, which `import roqsim` selects for this machine — set `MUJOCO_GL` only to override. |

Every camera plugin reads its resolution/FOV from the named MuJoCo `<camera>` element (`resolution`,
`fovy`) rather than duplicating them in plugin config, and skips the (expensive) render while a
transport reports zero subscribers — gated on **every** output endpoint fed by that render pass
(`image`, `image_compressed`, *and* a subclass's `depth`/`points`), not on `image` alone, so a consumer
that wants only depth, or only the compressed stream, still gets frames. `camera_info` is deliberately
not a gate: it needs no render, so a lone info subscriber must not switch the renderer on. When
subscriber counts aren't knowable (no bridge loaded) the render is always on.

Colour goes out in both formats a real driver offers: raw `sensor_msgs/Image` and
`sensor_msgs/CompressedImage` on `<image topic>/compressed`, `image_transport`'s convention — so a
stack written against a hardware driver finds the topic it expects. Both come off the same array (the
ROS bridge owns the codec; no camera plugin imports one) and both skip the *publish* as well as the
render when unsubscribed, so the second stream costs nothing until something asks for it. Hence
on by default: `compressed: false` opts out, `jpeg_quality` (default 95, `image_transport`'s own)
sets the quality. `compressed: false` opts out of the compressed companions of both streams.

Depth goes out as **float32 metres** (`32FC1`, `inf` for "no return") by default, which is lossless in
the unit the renderer produces. `depth_encoding: 16UC1` publishes **millimetres with 0 for invalid**
instead — what a real RealSense driver puts on `depth/image_rect_raw`, so a stack or a bag comparison
written against hardware sees the format it expects, at half the bytes. It quantises to a millimetre
and cannot reach past 65.535 m, so `clip_far` is checked against that ceiling at load time rather than
saturating (an OAK-D's 100 m default therefore has to come down to opt in). A point cloud is
unaffected either way: it reprojects the float metres, whatever the depth topic advertises.

Every depth camera publishes intrinsics for the depth stream as well as the colour one, on the
`camera_info` beside its depth image — a consumer that rectifies or reprojects depth subscribes to
that topic, and given only the colour stream's it waits forever. A RealSense images depth through its
own optics, so its model carries a second MuJoCo camera at the depth optical frame and the depth
`camera_info` describes that camera; the OAK-D Pro and the Zivid render depth through the colour
camera, so both topics carry its numbers.

A `16UC1` camera also offers `<depth topic>/compressedDepth`, `image_transport`'s depth transport, so
a driver-shaped consumer finds that topic too. `depth_codec` picks the codec, and both are lossless —
the choice is size and time, not fidelity:

| codec | 1280×720 frame | why |
| --- | --- | --- |
| `png` (default) | 19 ms → 45 kB | `image_transport`'s own default. A rendered z-buffer has no sensor noise, so PNG's row filter predicts it almost exactly — smaller *and* faster here. |
| `rvl` | 42 ms → 370 kB | What a driver configured for speed emits, so this is the option when a bag has to match one byte for byte. Slower only because it is numpy against PNG's zlib in C. |

It is absent under `32FC1` because both codecs are 16-bit, which is the format's constraint rather
than a policy: asking for the topic anyway is an error, not a silent no-op. The encoder drops returns
past 10 m (`image_transport`'s own `depth_max` default, mirrored so the bytes match a driver's), so a
camera that sees further has to lower `clip_far` or switch the companion off rather than publish two
depth topics that disagree. Like the colour companion, it is skipped entirely while nothing
subscribes.

### Conventions for standalone sensor models

These rules bind every camera model bundled here (spawned via `spawn_sensor`); they are locked by
tests in `tests/test_spawn_sensor.py` and `tests/test_realsense_devices.py`:

- **Mount frame.** A device whose vendor publishes a ROS description is mounted by the frame its
  vendor macro attaches to the macro's `parent`, so the `pose` of a `spawn_sensor` is the
  `origin` a robot description gives the macro, whether the mount hangs in a world or on a robot: a
  pose copied from `<xacro:sensor_d435 ...><origin .../>` places the camera where
  `robot_state_publisher` would. For the RealSense models that frame is `camera_bottom_screw_frame`,
  the tripod screw, with `camera_link` (x along the lens normal, y left, z up) at the macro's fixed
  offset from it -- (0.0106, 0.0175, 0.0125) m on the D435 -- so a mount with no orientation looks
  along world +x. The mesh, collision box and cameras carry the vendor poses inside `camera_link`, and the
  manifest's `frames:` publishes the vendor chain from the mount. For `oakd_pro` that frame is
  `oakd_link`, which the vendor `oakd` macro attaches at its origin, with the RGB camera at identity
  in it. The `zivid` mount keeps a display convention instead -- it looks along local **+y**, +z up
  -- because Zivid publishes no ROS description to take a link from; a robot mount of the Zivid is
  refused for the same reason.
- **One camera per stream.** Each RealSense model renders colour from a camera at the vendor colour
  optical frame and depth from one at the depth optical frame (`d435_depth` etc.), each at its
  stream's data-sheet FOV and resolution, so depth, its `camera_info` and the point cloud are
  rendered from the frame they are stamped in. The OAK-D Pro renders depth through its RGB camera:
  depthai-ros aligns stereo depth to the RGB image by default (`i_align_depth`) and stamps it in
  `<name>_rgb_camera_optical_frame`.
- **Resolution.** A camera plugin draws through the render service (`ctx.render`), whose MuJoCo
  renderer sizes its offscreen framebuffer to the largest camera it draws, so a camera may declare a
  `<camera resolution>` above MuJoCo's default 640×480 (the RealSense depth cameras render 848×480). A sensor
  model's own `<visual><global offwidth/offheight>` has no effect: `MjSpec.attach` drops the child's
  visual-global settings.

## Bundled models

**One folder per model**: `models/<name>/<name>.xml` with that model's meshes in its own `meshes/`
subdir (reached bare through `<compiler meshdir="meshes">`) and its manifest, licence and thumbnail
beside it — the same layout `roqsim_manipulation_assets` and `roqsim_assets` use, and one
`roqsim.models.resolve_model` accepts directly. Adding or removing a sensor is one `mv`, and its licence
sidecar travels with the mesh it covers. Three of the nineteen have meshes that are **generated, not
committed** (`mid360`, `zivid`, `robin_w1g` — vendor CAD with unclear redistribution terms; see
`external/external_assets.yaml` and run `make external-resources`), which is the other reason the files
are grouped per device rather than pooled: nothing in a shared `meshes/` said which files a fresh
clone would be missing. `tests/test_sensor_model_layout.py` locks the layout, the mesh resolution and the
`package-data` globs.

| model | role |
|-------|------|
| `realsense_d435` | Intel RealSense D435i: visual mesh + a `d435_color` camera at the vendor colour optical frame and a `d435_depth` camera at the depth optical frame (87°×58° depth FOV, 848×480), mounted by `camera_bottom_screw_frame`. Spawn with `spawn_sensor: {model: realsense_d435, pose: ...}`; its manifest auto-attaches the `realsense_d435` plugin and the D435i's `imu` (at the vendor gyro optical frame, lazy), and publishes `camera_bottom_screw_frame` → `camera_link` → `camera_color_frame` → `camera_color_optical_frame`, the depth frames and the IMU frames. `device_name` (default `camera`, the macro's own) prefixes every frame, so a second D435 on one robot sets its own. Mesh converted from `realsense2_description`'s `d435.dae` (Apache-2.0 — see `models/realsense_d435/REALSENSE_D435_MESH_LICENSE`); every pose from `_d435.urdf.xacro` and `_d435i_imu_modules.urdf.xacro`. |
| `realsense_d415` | Intel RealSense D415: visual mesh + a `d415_color` camera at the vendor colour optical frame and a `d415_depth` camera at the depth optical frame (65°×40° depth FOV, not rendered by the colour-only plugin), mounted by `camera_bottom_screw_frame`; colour and depth frames as for the D435. Its manifest auto-attaches `realsense_d415`. Mesh from `realsense2_description`'s `d415.stl` (decimated to ~13k tris via Blender, Apache-2.0 — see `models/realsense_d415/REALSENSE_D415_MESH_LICENSE`); poses from `_d415.urdf.xacro`. |
| `realsense_d455` | Intel RealSense D455: visual mesh + a `d455_color` camera at the vendor colour optical frame (59 mm from the depth frame, on the other side of it from the D435's) and a `d455_depth` camera at the depth optical frame (87°×58° depth FOV, 848×480), mounted by `camera_bottom_screw_frame`, with the D455's wide 87°×62° colour FOV baked in (fovy 62° + the 640×400 / 1.6-aspect resolution ⇒ ~87° horizontal). Its manifest auto-attaches `realsense_d455`. Mesh from `realsense2_description`'s `d455.stl` (decimated to ~6k tris via Blender, Apache-2.0 — see `models/realsense_d455/REALSENSE_D455_MESH_LICENSE`); poses from `_d455.urdf.xacro`. |
| `mid360` | A standalone Livox Mid-360 3D-lidar mount: visual meshes (grey housing + blue laser dome) + a `mid360` scan site at the dome's optical centre. It ships **no** baked FOV geom -- `show_fov` synthesises the coverage volume from its manifest's angular `fov:` band. Spawn with `spawn_sensor: {model: mid360, pose: ...}`; its manifest (`mid360.manifest.yaml`) auto-attaches `livox_mid360` (frame `livox_frame`). Add `show_fov: true` to draw the translucent 360°×59° sector shell, out to the manifest's 40 m detection range. The meshes are tessellated (Open CASCADE) and decimated from Livox's own Mid-360 STEP assemblies (housing + FOV) — see `models/mid360/MID360_MESH_LICENSE` for provenance. |
| `zivid` | A standalone Zivid 3 XL250 mount: visual mesh (dark housing, glass strip + two lens windows) + a `zivid_color` camera at the +x optical module (looks along +y), plus a hidden 39° square FOV mesh that is **never drawn** (see below). Spawn with `spawn_sensor: {model: zivid, pose: ...}`; its manifest (`zivid.manifest.yaml`) auto-attaches `zivid`. Add `show_fov: true` to draw a translucent frustum synthesised from `zivid_color`, spanning the manifest's 1.3–5 m working range: a model with a camera always takes the frustum path, so the baked envelope stays hidden. The housing mesh is decimated (~8k tris via Blender) from Zivid's own Zivid 3 STL; optical parameters (baseline, FOV, focus) come from the XL250 datasheet — see `models/zivid/ZIVID_MESH_LICENSE` for provenance. |
| `oakd_pro` | Luxonis OAK-D Pro, mounted by its vendor `oakd_link`: a **box** at the source URDF's collision dimensions (2.25 × 9.7 × 3 cm), the vendor inertial (0.061 kg and the xacro's tensor), and an `oakd_rgb` camera at the vendor `oakd_rgb_camera_optical_frame`. Spawn with `spawn_sensor: {model: oakd_pro, ...}`; its manifest auto-attaches `oakd_camera` (stamped `{device_name}_rgb_camera_optical_frame`) and publishes `oakd_link` → the RGB, left and right camera frames and optical frames (0.075 m baseline) and the IMU frame. `device_name` defaults to `oakd`, the vendor macro's own. `roqsim_mobile`'s `turtlebot4` mounts it on its camera bracket. **No mesh on purpose**: the upstream `oakd_pro.dae` is 12 MB / 152k tris, and a decimated copy was reviewed against the box and judged not worth carrying — what the model exists to provide is the camera. `external/convert/build_oakd_pro.py` writes the MJCF and the frame chain from `turtlebot4_description`'s `urdf/sensors/oakd.urdf.xacro` @ 7fd29fb (Apache-2.0 — see `models/oakd_pro/OAKD_PRO_LICENSE`). |
| `robin_w1g` | A standalone Seyond Robin W1G solid-state-lidar mount: visual mesh (dark wedge housing, window on +x, rear connector) + a `robin_w1g` scan site just inside the window, and, like the Mid-360, **no** baked FOV geom. Spawn with `spawn_sensor: {model: robin_w1g, pose: ...}`; its manifest (`robin_w1g.manifest.yaml`) auto-attaches `seyond_robin_w1g` (frame `seyond`, the driver's default). Unlike the 360°-dome Mid-360 it looks *forward* along +x (with no orientation it faces a wall). Add `show_fov: true` to draw the translucent 120°×74.9° sector shell, out to the manifest's 70 m spec'd detection range (not the 150 m maximum). The mesh is tessellated (Open CASCADE) and decimated from Seyond's own Robin W1G STEP; the FOV sector follows the capture plugin's field — see `models/robin_w1g/ROBIN_W1G_MESH_LICENSE` for provenance. |
| `sick_s300` | SICK S300 safety laser scanner: housing mesh + a `scan` site. Its manifest attaches `lidar` as Neobotix's `neo_sick_s300-2` driver publishes it (541 rays over 270° with the last on +135°, header 0.01–29 m, returns measured 0.05–30 m, 10 mm steps, 25 Hz), excluding only its own `mount`, stamped in `lidar_1_link` (the Neobotix link name). Mounted by `roqsim_mobile`'s `mp_400` (one) and `mpo_700` (two). Mesh and link frame from Neobotix `neo_simulation2` — see `models/sick_s300/sick_s300_LICENSE`. |
| `sick_microscan3` | SICK microScan3 Core safety laser scanner: housing mesh + a `scan` site. Its manifest attaches `lidar` as SICK's `sick_safetyscanners2` driver publishes it (715 rays over 275° with the last on +137.5°, 0.1–40 m, 25 Hz), excluding only its own `mount`, stamped in `lidar_1_link`. Mounted twice by `roqsim_mobile`'s `mpo_500`. Mesh and link frame from Neobotix `neo_simulation2` — see `models/sick_microscan3/sick_microscan3_LICENSE`. |
| `sick_nanoscan3` | SICK nanoScan3 safety laser scanner: housing mesh + a `scan` site. Its manifest attaches `lidar` as SICK's `sick_safetyscanners2` driver publishes it (1651 rays over 275° with the last on +137.5°, 0.1–40 m, 33.3 Hz), excluding only its own `mount`, stamped in `lidar_1_link`. Mounted twice by `roqsim_mobile`'s `rox_diff`. Its vendor link frame is **z-down**, so it renders inverted unless mounted at the vendor joint origin — see the MJCF header. Mesh and link frame from Neobotix `rox`, whose repository declares its licence in the package manifest and ships no licence text — see `models/sick_nanoscan3/sick_nanoscan3_LICENSE`. |
| `sick_tim571` | SICK TiM571 2D lidar: housing mesh + a `scan` site. Its manifest attaches `lidar` as SICK's `sick_scan_xd` driver publishes it (811 rays over 270° with the last on +135°, header 0–100 m, returns measured 0.05–25 m, 15 Hz), excluding only its own `mount`; it has no default `frame_id`, so the mount names it. Mounted twice by `roqsim_mobile_manipulation`'s `tiago_pro`, which overrides the values PAL's configuration and `sick_tim` driver set differently. Mesh and link frame from PAL `pal_urdf_utils` — see `models/sick_tim571/sick_tim571_LICENSE`. |
| `rplidar_a1` | Slamtec RPLIDAR A1 2D lidar: housing mesh + a `scan` site. Its manifest attaches `lidar` as `rplidar_ros` publishes it on a TurtleBot 4 (1080 rays from π − 359° to π, 0.15–12 m, 5.5 Hz), excluding only its own `mount`, stamped in `rplidar_link`. Mounted by `roqsim_mobile`'s `turtlebot4`, which overrides it to the 360 rays of Clearpath's datasheet (1° angular resolution). Mesh and link frame from `turtlebot4_description` — see `models/rplidar_a1/rplidar_a1_LICENSE`. |
| `rplidar_c1` | Slamtec RPLIDAR C1 2D lidar: housing mesh + a `scan` site. Its manifest attaches `lidar` as `sllidar_ros2` publishes it (720 rays over −π..π with the last on π, 0.05–12 m, a too-close surface at its measured distance, 10 Hz), excluding only its own `mount`, stamped in `laser` and publishing Husarion's `rplidar_link` → `laser` chain. Mounted by `roqsim_mobile`'s `rosbot` and `lgdxrobot2`. Mesh and link frames from Husarion `husarion_components_description` — see `models/rplidar_c1/rplidar_c1_LICENSE`. |
| `rplidar_s3` | Slamtec RPLIDAR S3 2D lidar: housing mesh + a `scan` site. Its manifest attaches `lidar` as `sllidar_ros2` publishes it (3240 rays over −π..π with the last on π, 0.05–40 m, a too-close surface at its measured distance, 10 Hz), excluding only its own `mount`, stamped in `laser` 30.5 mm above the housing base, the frame Husarion names `<name>_laser`. Mounted by `roqsim_mobile`'s `panther`. Mesh and link frame from Husarion `husarion_components_description` — see `models/rplidar_s3/rplidar_s3_LICENSE`. |
| `lds01` | ROBOTIS LDS-01 2D lidar: housing mesh + a `scan` site. Its manifest attaches `lidar` as `hls_lfcd_lds_driver` publishes it (360 rays with the last on 2π − 1°, 0.12–3.5 m, range-dependent noise, 5 Hz), excluding only its own `mount`, stamped in `base_scan`. Mounted by `roqsim_mobile`'s `turtlebot3_waffle` and `raspimouse`. Mesh and link frame from ROBOTIS `turtlebot3_description` — see `models/lds01/lds01_LICENSE`. |
| `omron_os32c` | Omron OS32C safety laser scanner: a **primitive** housing (133.0 × 142.7 mm body, 100 mm sensor head, 104.5 mm overall, 1.3 kg) + a `scan` site 67 mm above its base, all from Omron's data sheet Z298-E2-05-X. Its manifest attaches `lidar` with the data sheet's 270° at 0.4°, 15 m warning zone and a derived 25 Hz, laid out as the ROS 1 `omron_os32c_driver` publishes it (677 rays over ±135.2°, header 0.002–50 m, no return 50.0, no noise figure in the data sheet), excluding only its own `mount`, stamped in `laser`. Mounted by `roqsim_mobile_manipulation`'s `frankie`, which overrides the field to the LD platform's 240°. **No mesh on purpose**: Omron's CAD is for personal reference only and the community model has no licence — see `models/omron_os32c/omron_os32c_LICENSE`. |
| `hokuyo_ust` | Hokuyo UST-10LX 2D lidar: housing mesh + a `scan` site. Its manifest attaches `lidar` as `urg_node` publishes it (1081 rays over 270° with the last on +135°, header 0.06–10 m, returns measured 0.021–30 m, the device's error codes 0.004 m for too close and 65.533 m for no return, 40 Hz), excluding only its own `mount`, stamped in `lidar2d_0_laser` 47.4 mm above the bracket base. Mounted by `roqsim_mobile`'s `ridgeback`, `husky_a200` and `warthog` (two, each limited to ±90°). Mesh and link frames from Clearpath `clearpath_sensors_description` — see `models/hokuyo_ust/hokuyo_ust_LICENSE`. |
| `sick_lms1xx` | SICK LMS111 2D lidar: housing mesh + a `scan` site. Its manifest attaches `lidar` as Clearpath's `LMS1xx` driver publishes it (541 rays over 270° with the last on +135°, header 0.01–20 m, returns measured 0.5–20 m, 50 Hz), excluding only its own `mount`, stamped in `lidar2d_0_laser`. Clearpath's `sick_lms1xx` accessory. Mesh and link frames from Clearpath `clearpath_sensors_description` — see `models/sick_lms1xx/sick_lms1xx_LICENSE`. |
| `spot_body_camera` | One Boston Dynamics Spot body camera station: a `mount` at the station's depth frame (Spot's camera frames are optical frames), a `spot_depth` camera there (424×240) and a `spot_fisheye` camera 7.65 cm along +x (640×480), each carrying its lens as `sensorsize`/`focalpixel` so MuJoCo renders the published K. Its manifest auto-attaches `spot_body_camera` and publishes `<station>` → `<station>_fisheye`; `device_name` is the station. **No geometry**: the housings are part of the Spot body mesh. Boston Dynamics publishes no camera intrinsics or sizes (the robot reports them at runtime), so the values are what a Spot reports through `spot_ros2`, averaged over its five stations — see the MJCF header and `models/spot_body_camera/spot_body_camera_LICENSE`. |
| `velodyne_vlp16` | Velodyne VLP-16 (Puck) lidar: housing mesh + a `scan` site. Its manifest attaches `lidar` casting one plane of its 16 as the driver's `velodyne_laserscan` publishes it (898 rays of 0.007 rad from −π, header 0–200 m, returns measured 0.9–100 m, too close and no return `+inf`, 10 Hz), excluding only its own `mount`, stamped in `velodyne` 37.7 mm above the housing base. Mounted by `roqsim_mobile`'s `clearpath_jackal`. Meshes and link frames from Dataspeed `velodyne_description` — see `models/velodyne_vlp16/velodyne_vlp16_LICENSE`. |

The twelve scanners, the three RealSense cameras, the OAK-D Pro and the Spot body camera are device models a robot
mounts from its manifest: a `spawn_sensor` whose `parent_frame` is the vendor's parent link (a body of the robot or
an entry of its `frames:`) and whose `pose` is the origin the robot description gives the vendor macro, overriding a
value only where its vendor configuration differs. The RealSense MJCFs
and their manifests' `frames:` blocks are written by `external/convert/build_realsense_devices.py`
from `realsense2_description` at a pinned realsense-ros tag, including the fixed
`camera_bottom_screw_frame` → `camera_link` offset.

The model name `realsense_d435` also names the capture plugin, in the other entry-point group: the
two are one device, the model placing it and the plugin rendering it.

## Demo world

`worlds/all_sensors_demo.yaml` places the camera and 3D-lidar mounts in the default empty room —
the `mid360`, `realsense_d435`, `realsense_d415`, `realsense_d455`, `zivid` and `oakd_pro` mounts (bringing `livox_mid360`,
`realsense_d435`, `realsense_d415`, `realsense_d455`, `zivid`, `oakd_camera`), the 2D `lidar` sharing
the Mid-360 mount, and two `fiducial_marker` targets — as a robot-free showcase and smoke test. Every
sensor draws its **field of view** (`show_fov`): the two lidars get a synthesised angular sector and
every camera mount a synthesised frustum — including the Zivid, whose bundled envelope stays hidden
because a model with a camera always takes the frustum path. A
`sensor_coverage_probe` then writes a coverage report + heatmap + 3D render to `./coverage`. Cameras and
the coverage render need a GL backend and the markers need the `markers` extra:

```bash
roqsim sim roqsim_sensors/src/roqsim_sensors/worlds/all_sensors_demo.yaml
```

## Sensor coverage estimation

`roqsim_sensors.coverage` answers, for a **fixed** world: *how much of the room and which objects are
observed, and by how many sensors (0..N)?* — and helps search for a sensor layout that reaches a target
coverage. It adds no new hard dependency (numpy + mujoco); the 2D heatmap needs the optional `coverage`
extra (`pip install 'roqsim_sensors[coverage]'`), the 3D render needs only mujoco.

- One shared FOV definition (`coverage/fov.py`: `SensorFov`, a posed angular sector — camera `FRUSTUM`
  or lidar `CONE_BAND`) with a per-type **adapter registry** (`coverage/adapters.py`) that extracts it
  from each sensor's own parameters. A new/special sensor gets a new adapter there; the sensor plugins
  are never edited.
- The engine (`coverage/engine.py`) gates each point by range → angular FOV → line-of-sight
  (`raycast.cast`, masking group 4 so an absent entity cannot occlude; an FOV-visualisation mesh
  is excluded by its alpha 0 instead, not by its group). Sampling (`coverage/sampling.py`) covers a
  3D room volume and object surfaces.
- Two outputs: an agent-digestible `report.json` (achieved coverage, per-object, uncovered regions,
  per-sensor contribution) and a human render (a top-down 2D heatmap and/or a 3D marker render).

Two front doors: the `sensor_coverage_probe` plugin (above) reports a world's coverage from its YAML;
the **`roqsim sensors coverage` CLI** searches for placements with the agent in the loop:

```bash
roqsim sensors coverage catalog                              # sensor types, FOV, cost, mount constraints
roqsim sensors coverage estimate \             # evaluate a placement set
    --world <mjcf-or-world-yaml> --placements p.json --target k=1,frac=0.95 --render both --out run/
roqsim sensors coverage greedy \               # deterministic max-coverage baseline
    --world <w> --target k=1,frac=0.9 --types livox_mid360,oakd_camera --mount-z 3.0 --out run/
roqsim sensors coverage swept \                # what a moving sensor covered over a recorded run
    --recording run.mcap --frame robot/oakd/oakd_rgb --type oakd_camera --out swept/
```

To refine a layout: evaluate, read the gaps in `report.json`, adjust the placements, repeat
(`docs/coverage.rst`).

### A moving sensor: `swept`

A robot carrying a sensor asks a *trajectory* question rather than a layout one: how much did it
observe on the way. `swept` answers it from a run's recording (`roqsim sim world.yaml --record
run.mcap`): each recorded sample restores the full MuJoCo state -- the carrier and every moving
occluder where they were -- places the field of view at the frame's pose, runs the same
range -> FOV -> line-of-sight gate as `estimate` over the shared sample set, and ORs the result into
a union. The sensor, its frame and its range are chosen after the run.

- **The mount is `--frame`**, a frame path: an entity's root, body, site, camera or declared frame
  (`robot/oakd/oakd_rgb`), or a body, site or camera of the world's own MJCF by its MuJoCo name
  (`gantry_cam`). `--pose` offsets it in the frame's coordinates. A camera frame brings its own
  intrinsics and MuJoCo camera axes; `--config` overrides them and sets the range. On any other frame
  the catalog entry for `--type` and `--config` state the field of view, looking along the frame's +x.
- **`--from`/`--to`** bound the window, and **`--rate`** thins it, never above the recording's rate.
- **The report** has the static estimate's shape -- fraction, `per_object`, `per_region`,
  `uncovered_regions` -- plus a `swept` block with the covered and sampled areas (per xy column of
  the volume grid, `-1.0` without one), the evaluations and the visit distribution.
- **It is a lower bound, sampled at the recording's rate**: the field of view is never interpolated
  between samples, because an interpolated one has no line-of-sight test behind it.

## Test

```bash
python -m pytest roqsim_sensors/tests
```
