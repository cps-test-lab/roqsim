.. _spot-sdk:

Spot's own Python client (``roqsim_spot_sdk``)
==============================================

A program written for the real Spot with Boston Dynamics' Python SDK (``bosdyn-client``) runs
against a simulated Spot with two changes: where it connects, and which certificate it trusts. The
``spot_sdk_server`` plugin serves the SDK's gRPC services over TLS, for as long as the simulation
runs, without ROS.

The SDK is Boston Dynamics' proprietary software under its own licence (20191101-BDSDK-SL), whose
condition 2(c) allows its use with a software-based simulation. ``roqsim_spot_sdk`` installs
``bosdyn-api`` from PyPI and copies nothing of it; ``roqsim_spot_sdk/THIRD_PARTY.md`` has the
licence's conditions. roqsim is not affiliated with or endorsed by Boston Dynamics.

Running it
----------

A world asks for the server by nesting it under the Spot it serves:

.. code-block:: yaml

   components:
     - spawn_robot: {model: spot}
       name: robot
       components:
         - spot_sdk_server: {}

``roqsim_spot_sdk:spot_sdk`` is that world. Start it, then run the example, a program written the way
an SDK user writes one, from another shell::

   $ roqsim sim roqsim_spot_sdk:spot_sdk --headless
   INFO roqsim_spot_sdk.plugin: spot_sdk_server (robot): serving the Spot SDK at 127.0.0.1:50443, any credentials
     trust: create_standard_sdk(..., cert_resource_glob='~/.local/share/roqsim/spot_sdk/ca.pem')
     then:  robot.update_secure_channel_port(50443)

   $ python -m roqsim_spot_sdk.examples.walk_and_look
   robot: robot (spot, roqsim simulation)
   e-stop released; powering on
   standing, body 0.46 m above the ground
   walked 1.57 m for 1.50 m commanded (0.5 m/s for 3.0 s): +5 %
   state: motors STATE_ON, joints fl.hx +0.13, fr.hx -0.13, hl.hx +0.13, ...
   image frontleft_fisheye_image: 640x480, 13109 bytes, sensor frame frontleft_fisheye
   ...
   image back_depth: 424x240, 203520 bytes, sensor frame back
   sat and powered off: motors on is False

It authenticates, syncs time, takes the lease, releases the e-stop, powers on, stands, walks at a
velocity for a set time, reads the state, fetches an image from each station, sits and powers off.
It needs ``bosdyn-client`` (``pip install 'roqsim_spot_sdk[client]'``); ``make venv`` installs it.

A program of your own changes the lines that say where the robot is:

.. code-block:: python

   sdk = bosdyn.client.create_standard_sdk("MyClient", cert_resource_glob=ca)  # the CA it trusts
   robot = sdk.create_robot("127.0.0.1")
   robot.update_secure_channel_port(50443)                                    # the port
   robot.authenticate(username, password)

``roqsim spot-sdk cert`` prints the CA's path.

Configuration
-------------

.. code-block:: yaml

   spot_sdk_server:
     port: 50443          # TLS port; 0 takes a free one, reported on robot/spot_sdk_server/address
     bind: 127.0.0.1      # loopback; another address opens the robot to that network
     credentials: null    # {username, password}: only those log in; null accepts any login
     certificate: null    # {cert, key, ca}: PEM files to serve and to trust instead of the default
                          #   (relative to the world that declares the server; a file an
                          #   override sets, to the world being run)

The first run starts as a Spot boots: sitting on the floor, the motors off, the e-stop not released.
Every later run starts sitting with the motors off; the e-stop, the lease and the clients' tokens
keep their state across a reset, as a robot's would. There is no standing start, since the motors
never run while the e-stop is not released (below); a world that wants Spot walking from the reset,
with no SDK client, leaves the server out.

**The certificate.** The SDK opens a channel per service authority (``auth.spot.robot``,
``api.spot.robot``, ...), so the server's certificate must cover ``*.spot.robot`` and the client must
trust its issuer. By default the server makes a CA and a server certificate the first time it runs,
under ``$XDG_DATA_HOME/roqsim/spot_sdk`` (else ``~/.local/share/roqsim/spot_sdk``), and reuses them
in every later run, so a program names one path once. The server's key is mode 0600; the CA's key
signs once and is not kept. Two worlds starting at once both make one in a scratch directory, and the
first to rename it into place wins: the other uses it. A given certificate that does not cover
``*.spot.robot`` is refused when the world starts.

**Its life.** The server starts when the world is set up and stops when it shuts down; a port in use
fails the start, naming it. It is a transport: ``roqsim render`` and the other previews leave it
out, and ``roqsim sim --no-communication`` drops it.

What each service answers
-------------------------

``auth`` gives a token for any login with a username (or the configured one) and refuses a wrong one
(``InvalidLoginError``); every call without a valid token, but a login and the robot id, is
``UNAUTHENTICATED``. A token is valid for 12 hours; the SDK fetches a fresh one every hour.
``directory`` lists what the server answers, each under its authority (``auth.spot.robot``,
``command.spot.robot``, ...); every other service is
absent, so ``ensure_client`` raises ``UnregisteredServiceNameError``. ``robot-id`` says the robot is a
simulation: species ``spot``, serial ``roqsim-<entity>``, release ``roqsim simulation``.

``time-sync`` answers with the robot's clock, and after three round trips with an estimate of the
client's skew against it: the NTP offset of the fastest of the last ten.

**The robot's clock is simulation time.** It starts at the wall-clock time the server started and
advances only with the simulation, continuously over resets. A velocity commanded for three seconds
is held for three simulated seconds of the end time the client sent, so the distance is the speed
times the time. Under realtime pacing it reads like the robot's own clock. While the run is paused, or slower than
realtime, it falls behind the wall clock and a client's skew estimate, refreshed by the SDK every
60 s, goes stale by as much, and the end times it computes then last that much longer: run the world
with ``pacing: realtime`` (the example world does), and a pause stretches the next commands.

``lease`` keeps who holds the body: acquire, take, return, retain and list the ``body`` resource, one
epoch per server, the holder stale 5 s after its last use. Another resource is refused, so is an
acquire while someone fresh holds the body. A command carrying an older lease, or one whose first
sequence number the server never issued, raises ``LeaseUseError``: only an acquire or a take
advances the body's lease, and a client advances only the subleases it made of it.

``estop`` keeps the software e-stop as the robot does: a configuration of endpoints, each checking
in within its timeout with the answer to the server's challenge. With no endpoint configured, or one
past its timeout, the robot is stopped (``ESTOP_LEVEL_CUT``), so ``robot.is_estopped()`` is true until
a client releases it.

**The motors are never on while the e-stop is not released.** Whatever puts it at ``CUT`` or
``SETTLE_THEN_CUT`` -- a stop, a lapse, an endpoint registered anew, a configuration replaced -- and
however the motors came on, a power-on through another interface such as ``spot_locomotion``'s
``motor_power`` included, they are cut, or the robot sits and then they are, at the next step or
the next drain of a paused run. A power cut also ends the robot command running
(``STATUS_COMMAND_OVERRIDDEN``), but a stop or a safe power off, and so does a power-on that ends a
sit before the cut.

**A stop latches.** Every check-in at ``CUT`` or ``SETTLE_THEN_CUT``, every endpoint that misses
its timeout, and every endpoint registered or deregistered and configuration replaced, is a stop,
and the server acts on it at the next step, or at the next drain of a paused run, whatever the level is by then: ``CUT`` cuts the motors -- the legs go limp and the robot folds
onto the floor -- and ``SETTLE_THEN_CUT`` sits it first. A stop released before the robot moved, or a
lapse followed by a valid check-in, still stops it, and the motors stay off until a new power-on; a
power-on asked for before the stop is refused. A sit before a cut -- ``SETTLE_THEN_CUT``, a safe
power off -- brings a walking robot to rest first, as ``spot_locomotion``'s sit does, and cuts the
motors where the robot is if it has not sat within 6 s. While it does, a stand, a sit or a velocity
is refused (``NotPoweredOnError``); a power-on the e-stop allows ends it and keeps the motors on. The
server checks every 50 ms, so a stop is acted on while nothing steps or asks; motors a paused run
powers on through another interface are cut at its first step, before anything moves. Lease staleness and e-stop timeouts are about whether
a client still talks, and run on the wall clock.

``power`` switches the leg motors: on holds the legs where they are, off makes them limp. Power on is
refused while the e-stop is not released (``EstoppedError``); its feedback answers
``STATUS_ESTOPPED`` where the e-stop stops between the request and the step that would carry it out.
While the run is paused, the motor power the robot reports is read from the model. The robot's own
power, its payload
ports and its radio are not simulated (``InvalidRequestError``), and fan control and the safety-stop
reset are not served (``UnimplementedError``).

``robot-state`` reads the model when asked: motor power (``POWERING_ON``/``POWERING_OFF`` while a
change is pending), shore power off, one battery at 100 % that never drains, the software e-stop and a
hardware one never pressed, the twelve leg joints under the API's names ``fl.hx`` ... ``hr.kn`` with
position, velocity and load (the actuator's force), the frames ``body``, ``odom``, ``vision``,
``flat_body`` and ``gpe`` with ``body`` at the root, the body's velocity in ``odom`` and ``vision``,
and each foot's position and contact. It has no ``manipulator_state``, so ``robot.has_arm()`` is
false. ``odom`` and ``vision`` are both ground truth from the pose at the last reset, on the ground
under the body: they coincide and never drift. A read lands between two steps; joints, frames, feet
and velocities all describe one instant, the one the last step's poses describe. The lease is the
lease service's to report, as on the robot: ``RobotState`` has no field for it. Metrics, the
hardware configuration and the link model are not served (``UnimplementedError``).

``robot-command`` carries out, through ``spot_locomotion``, a mobility ``stand_request``, a
``sit_request``, an ``se2_velocity_request`` in ``body``, ``flat_body``, ``odom`` or ``vision`` held
until its end time, a ``stop_request``, and the full-body ``stop_request`` and
``safe_power_off_request`` (sit, then cut the motors). A sit while walking brings the body to rest
under the policy first, then folds the legs. A velocity runs to its end time even where the world
sets ``spot_locomotion``'s ``cmd_vel_timeout``. The feedback is read from the model: standing once
the policy has held the stance for half a second, sitting once the sit pose is reached, either only
while the body is upright, a
velocity ``STATUS_COMMAND_TIMED_OUT`` past its end time, and a command ``STATUS_COMMAND_OVERRIDDEN``
by a newer one or a power cut. ``MobilityParams.vel_limit`` clamps a velocity, and so does the
policy's trained range (1.5 m/s forward, 0.8 m/s sideways, 1.5 rad/s).

Refused, as the SDK raises them:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Error
     - For
   * - ``UnsupportedError``
     - the arm and the gripper; ``se2_trajectory``, ``stance``, ``follow_arm``, ``freeze``,
       ``selfright``, the battery-change pose, payload estimation, constrained manipulation, joint
       control; params asking for a body offset or rotation, a gait other than trot, stairs mode on,
       or an external force
   * - ``NotPoweredOnError``
     - a stand, a sit or a velocity with the motors off, or while the e-stop is not released
   * - ``NoTimeSyncError``
     - an end time in a clock the robot never synced with
   * - ``ExpiredError``
     - an end time already past
   * - ``UnknownFrameError``
     - a velocity frame other than the four above
   * - ``InvalidRequestError``
     - a velocity without an end time; an empty command

Defaults a robot applies and the simulation does not -- obstacle avoidance, stair detection, terrain
and swing parameters, slew-rate limits -- are accepted and not carried out: refusing them would
refuse every command the SDK builds. No behaviour fault is simulated, so a fallen robot reports none,
and ``ClearBehaviorFault`` answers ``STATUS_NOT_CLEARED``.

``image`` offers, for each enabled body-camera station, ``<station>_fisheye_image`` (greyscale, or
colour on a station set to ``bgr8``), ``<station>_depth`` (millimetres, ``depth_scale`` 1000) and
``<station>_depth_in_visual_frame``, with size and pinhole intrinsics from the station's
``camera_info``; a station switched off is not listed. ``GetImage`` claims the station's stream,
which renders on demand, and answers with the next frame of its 15 Hz grid: JPEG by default for a
visual source and RAW for depth, ``quality_percent`` and ``resize_ratio`` in (0, 1] applied, stamped
in robot time, with the sensor frame (``<station>_fisheye`` or ``<station>``) and a snapshot from
``body`` to it. An unknown source (``UnknownImageSourceError``), a pixel or image format the source
does not offer, a ratio outside (0, 1], and no frame within 3 s -- a paused run, a machine that cannot
render (``SourceDataError``) -- are refused with their ``ImageResponse`` status. A reset ends a wait
for a frame the same way, and releases the stream.

**A request the simulation does not run in time is not run.** A request that reaches the
simulation -- a command, a state read, an image claim -- waits 5 s for the physics thread, which runs
it between steps or, while paused, in the driver's idle loop. A simulator that neither steps nor idles
in that time answers ``CODE_INTERNAL_SERVER_ERROR``, and the request is cancelled: it is not carried
out once the simulation comes back. A power command is answered at once, as the robot answers it,
and its feedback says it is in progress, for as long as the simulation stalls; one it reaches only
after the same 5 s is dropped then, and its feedback answers ``STATUS_INTERNAL_ERROR``. A
velocity's end time is turned into simulation time when the command is carried out, so a reset in between cannot shift it.

Not checked against a real Spot
-------------------------------

What the server answers is read from the SDK's client code and protos, not measured on a robot.
These were chosen with no robot to compare against:

* timings: power on and off (applied at the next step), the 1.5 s stand and sit ramps, how long a
  safe power off takes;
* every error text and message;
* that a robot with no e-stop endpoint configured reports ``ESTOP_LEVEL_CUT``;
* that an endpoint missing its timeout cuts the motors at once: its ``cut_power_timeout`` is kept and
  reported, not waited for while the robot sits;
* that a command during a safe power off is refused, and that a power-on ends the sit before the cut;
* the lease's stale time (5 s), and that the body has no ``mobility`` sub-resource to lease;
* the authority names other than ``auth``, ``api`` and ``id.spot.robot``, which the SDK hard-codes;
* how many time-sync round trips a robot wants before its estimate is ``STATUS_OK`` (three here);
* that a velocity's feedback turns ``STATUS_COMMAND_TIMED_OUT`` at its end time, and the
  ``STATUS_TOO_DISTANT`` limit on an end time (not enforced here);
* the image formats a robot chooses by default, the pixel formats each source offers, and the source
  list of a given robot;
* which frames a robot's snapshots carry, and which one is their root (``body`` here);
* the sign convention of a joint's ``load`` (the actuator's force here), and the order of the
  joints (hip x of every leg, then hip y, then knee, the policy's order, here);
* the velocity limits (the policy's trained range, not the robot's), the sit pose and the height
  the robot stands at;
* the robot-id's serial, version and release fields, which say it is a simulation.
