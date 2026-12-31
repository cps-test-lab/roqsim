# Third-party assets & provenance

This package vendors a robot-description from **MuJoCo Menagerie** and consumes (without committing) a
pretrained locomotion policy from **NVIDIA Isaac**.

## Robot model — MuJoCo Menagerie (committed, BSD-3-Clause)

- **Upstream:** https://github.com/google-deepmind/mujoco_menagerie/tree/main/boston_dynamics_spot
- **Commit pinned:** `71f066ad0be9cd271f7ed58c030243ef157af9f4`
- **License:** BSD 3-Clause — Copyright (c) 2021, Clearpath Robotics Inc. Full text in
  `src/roqsim_quadruped/models/LICENSE.mujoco_menagerie`. (Menagerie derived the model from the
  publicly available `bdaiinstitute/spot_ros2` URDF.)

| Vendored file | Upstream path (in mujoco_menagerie) |
| --- | --- |
| `models/spot.xml` | `boston_dynamics_spot/spot.xml` — **adapted** for roqsim: base body `body`→`base_link` and freejoint `freejoint`→`base_free`; added a `lidar` site; dropped the tracking/spot `<light>`s, `<option>`, `<visual>` and the `keyframe` (the roqsim world provides ground, lighting, timestep); base `pos` z set to the standing rest height at the policy's default pose. **Position actuator gains changed from Menagerie's untuned `kp=500 kv=40` to `kp=60 kv=1.5`** to match the policy's training PD (Isaac stiffness=60, damping=1.5). **Masses + inertias scaled ~0.65× to ~32.5 kg total** (real Spot): Menagerie's 50.34 kg is ~1.5× too heavy for the soft PD, which sagged the default stance. **Foot contact retuned** (friction 0.8→2.0, `solimp` stiffened) for the policy's near-no-slip assumption. **Leg geometry and joint ranges set to spot_description's** (rai-opensource/spot_description @ `156d1802bfb117f219dbfce7597d283d5fabc968`, the submodule `bdaiinstitute/spot_ros2` pins; `urdf/spot_macro.xacro`): upper legs 0.110945 m (Menagerie 0.1108) out from the hips, knees 0.3205 m (0.32) below them, `fr_hy` up to 2.29511 rad (2.24363) and the four knees' upper bounds; its joint velocity limits, which MJCF cannot express, go to `spot_locomotion` from the manifest. Bodies, joints, geoms and joint ordering are otherwise verbatim. |
| `models/meshes/*.obj` | `boston_dynamics_spot/assets/*.obj` — the 23 meshes referenced by the leg-only model, with 13 of the 18 **visual** meshes **decimated** (Blender: vertices welded, then Collapse, 5000-tri cap) for viewer/render performance; the body shell `body_1`, the four meshes already under the cap and the 5 **collision** meshes are verbatim. Shape is preserved; see "Decimated meshes" in `README.md`. |

## Body camera poses and lenses — public sources (facts only, nothing copied)

Boston Dynamics publishes the five stations, their frame names and the camera frame convention, but
no camera extrinsics, sizes or intrinsics: the robot reports them at runtime (Spot SDK
`docs/concepts/robot_services.md`). Each value in `spot.manifest.yaml` and in
`roqsim_sensors`' `spot_body_camera` device names one of:

| source | pin | what it gives |
| --- | --- | --- |
| Spot SDK, github.com/boston-dynamics/spot-sdk | `04537ddafe0641d1751af3eb9e76cb785fc18594` (5.2.0) | the stations and frames (`docs/concepts/geometry_and_frames.md`, `docs/concepts/about_spot.md`), depth in millimetres (`protos/bosdyn/api/image.proto`), the image rotation that levels each station (`python/examples/get_image/get_image.py` `ROTATION_ANGLE`), the 4 m operating range |
| spot_ros2, github.com/bdaiinstitute/spot_ros2 | `949feb7b0d702d1923e5b5dd5c0a4a7728ddc88f` | topics, encodings, `camera_info` (plumb_bob, D = 0), QoS, the 15 Hz image rate, frame names; its `spot_description` submodule @ `156d1802bfb117f219dbfce7597d283d5fabc968` for `base_link` at `body` |
| A Spot, read through spot_ros2 | -- | each station's pose in `body` (the tf), image sizes and intrinsics (`camera_info`), the fisheye-to-depth offset: one robot's calibration, as it reported it |

## Locomotion policy — NVIDIA Isaac (NOT committed, fetched locally)

- **Upstream weights:** `spot_policy.pt` + `spot_env.yaml` from NVIDIA's public asset bucket
  `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.0/Isaac/Samples/Policies/Spot_Policies/`
  (also under `4.5/`). Trained on Isaac Lab's `Isaac-Velocity-Flat-Spot-v0`.
- **License:** **NVIDIA asset license** — downloadable anonymously (no login) but **local/internal R&D
  use only; may not be modified or redistributed.** Therefore `spot_policy.pt` (and `spot_env.yaml`)
  are **not committed** (`.gitignore`); `fetch_policy.py` downloads them on demand. Nor is the policy
  converted: every other policy in roqsim runs as ONNX, but a conversion is a modification, so
  `spot_locomotion` loads it as TorchScript, with torch from the optional `spot` extra. This differs
  from the G1's walk policy, which is BSD-3, converted to ONNX and shipped in-repo.
- `policy/spot.yaml` is **our own** deploy config, *transcribed* from the fetched `spot_env.yaml` +
  the open-source `isaacsim.robot.policy.examples` Spot class (Apache-2.0 / BSD-3). It records the
  joint order, default pose, action scale, obs layout and timing — read, not guessed — and IS
  committed.

The observation/action convention in `plugins/spot_locomotion.py` (48-d obs: base lin/ang vel,
projected gravity, velocity command, joint pos/vel relative to default, last action; action =
`default_pose + a * 0.2` written to the position actuators) is re-implemented from that env config so
the policy runs on exactly the conventions it was trained on.

### Fully-redistributable fallback

If a redistributable checkpoint is ever needed, train `Isaac-Velocity-Flat-Spot-v0` (Isaac Lab,
BSD-3) or MuJoCo Playground's Spot joystick task (Apache-2.0) and export an ONNX policy
(`external/train/export_policy.py`) with the same 48→12 convention. It would ship in-repo and load on
onnxruntime like the humanoids' policies, and the `spot` extra and its torch would go.
