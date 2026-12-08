# Jingle Bells for two G1s

Two fixture-mounted Unitree G1 humanoids play the 16-bar *Jingle Bells* refrain at 112 BPM. The pianist uses the articulated-hand G1 and a compliant pad on its right index finger. The drummer uses the 29-DOF rubber-hand G1 and two mounted mallets. The instrument set is a custom five-key acoustic piano (C4–G4) and two single-headed concert toms.

## Record the performance

From this Isaac Lab checkout, run the following command on a CUDA machine. The first run downloads the pinned G1 models and compiles the Newton kernels.

```bash
uv run --extra video python examples/demos/holiday_band/play.py --movie --output logs/holiday-band
```

Open `logs/holiday-band/jingle-bells.mp4` to see and hear the performance. The camera cuts between the stage, hammers and drums. The microphones stay in the audience. The sound is rendered after the physics pass, so video playback runs at concert tempo regardless of simulation speed.

Omit `--movie` to watch the Newton viewer while recording audio. Use `--viz none` for an audio-only run. An existing Menagerie checkout can supply the robot models through `--robot-dir /path/to/mujoco_menagerie/unitree_g1`. For a short rehearsal with a different seating position and station spacing, run:

```bash
uv run python examples/demos/holiday_band/play.py --viz none --seconds 8 --spacing 1.6 --listener 2.4 -0.6 1.3 --output logs/rehearsal
```

All distances are in meters. The robots face +X, +Z is up, and the microphone pair faces the stage along −X. `--bpm` accepts 60–120. The score check in each take reports the actual performance at the chosen tempo.

## Contact and sound

The score supplies time, accent and destination to three arm controllers. Bounded inverse kinematics provides joint waypoints. Position drives apply torque to the articulated robots. Newton solves rigid dynamics, self-collisions and hydroelastic key contacts at 1,200 Hz. The arm controllers run at 200 Hz. The piano and drum arms start their strokes 55 ms and 7 ms early respectively to compensate for measured mechanical latency.

* Each key is an independent spring-return lever. Its tail pushes a freely sliding hammer into a compliant string contact point. Fourteen damped modes per wire determine the motion at the hammer point. Length, linear density, tension and bending stiffness set the pitches and overtones.
* Each drum has a hollow, rigid shell and nine circular-membrane modes. Newton measures the force and world position of each mallet impact. The contact load excites each mode according to its shape at the strike location.
* A three-by-three taxel array on the index pad reads skin displacement in meters. Local pressure follows Newton's linear material law. The controller integrates pressure over the sampled area and relieves the stroke above its accent-dependent setpoint. A separate Newton contact sensor records the solver's vertical force for comparison. The take records the raw taxel status and counts depth-limited readings. [Jessica Yin's Newton implementation](https://github.com/newton-physics/newton/pull/5733)
* Measured hammer and mallet force histories drive the audio. A stiff-string mode expansion, soundboard resonances and circular-membrane modes evolve at 48 kHz. The tom response depends on strike radius. Direct sound and first reflections from the stage and rear wall reach the two microphones with distance-dependent attenuation and propagation delay.

The modal state feeds back into Newton on every physics tick. The moving contact surface has the equivalent mass that gives the center driving point its discrete compliance. A generalized force advances the freely ringing surface, then Newton solves contact with the incoming hammer or mallet. The measured signed load advances the modal state. The take reports the largest difference between contact-surface and modal displacement for every voice. The drum uses a flat contact surface with a center-matched mass, so an off-center strike introduces a spatial approximation.

The five-string piano has open strings and a guided action. The acoustic model uses two soundboard resonances and direct and reflected radiation in air. Detailed concert-grand escapement, soundboard deformation, calibrated sound pressure and room diffraction would require additional instrument and room data.

## Inspect a take

| File | Contents |
| --- | --- |
| `jingle-bells.wav` | Stereo floating-point microphone recording |
| `performance.json` | Measured attacks, impulses, score matches, timing errors, extra strikes and touch measurements |
| `telemetry.npz` | Signed vertical contact forces in N, world-space contacts in m, raw taxels in m and status flags, mechanical joint coordinates, arm setpoints and measured positions in rad |
| `controller.json` | The score, per-hand joint names, IK waypoints, full initial robot pose, instrument targets, asset revision and control frequency |

The reference CUDA take at 112 BPM matched 51 piano attacks and 65 tom strikes with zero extras. Maximum absolute onset error was 24 ms for piano and 1.4 ms for percussion. All 51 key strokes produced resolved tactile hits. The maximum difference between modal and Newton displacement was 0.096 mm at the drumheads. The 200 Hz bench replay reproduced all 7,298 control updates across 21 arm joints.

An attack is matched to at most one score event on the same instrument and pitch within 120 ms. The report groups closely spaced mechanical rebounds. The audio uses the entire measured force history, including contacts below the reporting threshold.

## Transfer to a physical bench

The portable controller runs with Python and NumPy. Reproduce a recorded take through the G1 arm motor mapping with:

```bash
uv run python examples/demos/holiday_band/bench.py logs/holiday-band
```

`G1ArmPlayer(plan, "piano")` drives the seven right-arm joints. `G1ArmPlayer(plan, "drums")` drives both arms. Each player consumes a shared 200 Hz tick and the latest normal fingertip force in newtons (zero for the drummer). Its `write_arm_positions` method assigns named joint targets to the 29-DOF G1's arm motor slots in a caller-owned HG LowCmd. The hardware application owns synchronization, encoder feedback, control-mode handover, gains, motion limits and transport. [Unitree arm7 SDK example](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/example/g1/high_level/g1_arm7_sdk_dds_example.py)

The default physical setup has the following nominal targets.

| Measurement | Simulation value |
| --- | --- |
| Pelvis origin | 793 mm above the stage, heading +X, fixed to the fixture |
| Key surfaces | 880 mm above the stage, 29 mm pitch. E4 lies 405 mm forward and 270 mm to the right of the pianist's base axis |
| Keyboard action | 84 mm from the playing point to the pivot, 88 mm from pivot to hammer. Return stiffness 0.28 N·m/rad |
| C4 through G4 strings | Speaking lengths 693.4, 617.8, 550.4, 519.5 and 462.8 mm. Nominal tension 520 N per wire, linear density 3.95 g/m |
| Index pad | 12 × 12 × 8 mm, nine sampling sites on 4 mm centers. The nominal pressure gradient is 24 MPa/m |
| Tom heads | 284 and 208 mm diameter, playing surfaces 875 mm above the stage, centers 410 mm apart. Membrane tension 730 N/m and surface density 0.27 kg/m² |
| Drum mallets | 15 mm tip radius. Tip centers are 245 mm along local wrist +X and 55 mm along local −Z |

The reference take reached an 8.1 N vertical finger–key force in the contact solver. The peak area-integrated taxel estimate was 24.7 N. These measurements sample different quantities during transient contact. Their difference makes a load-cell calibration important before choosing physical touch setpoints.

The physical rig needs the same fixed pelvis pose, hand configuration, mallet mounts and instrument registration. `instruments.py` defines the dimensions, moving surfaces, tuning, pad and mallet offsets. Fit the electrical pad output to a reference force measurement, register the key and drum surfaces to each robot, then measure travel, strike force, pitch and decay on the bench. Use these measurements to replace the nominal drive, compliance and acoustic parameters. A free-standing performance also requires a validated balance controller.

The G1 assets are fetched from a pinned Menagerie revision under their BSD-3-Clause license. The published models use position actuators with nominal gains. Physical deployment remains contingent on calibration and a hardware trial. [Asset description and license](https://github.com/google-deepmind/mujoco_menagerie/tree/a03e87bf13502b0b48ebbf2808928fd96ebf9cf3/unitree_g1)
