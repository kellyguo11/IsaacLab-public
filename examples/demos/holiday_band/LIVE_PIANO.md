# Newton Piano Lab

[Watch the seated robot play](media/teleoperated-grand.mp4) · [Inspect the measured contacts and microphone tests](media/teleoperated-grand.json)

## Teleoperate the seated Agile ONE SN

Open [the concert grand](http://localhost:8767/) on the running simulation host. Select **Start playing**, then **Overhead**. Hover over a key to move the robot's hand there. Hold the key to lower the index finger and release it to lift. Try **1** and **D** together for C3 and E4. Watch the physical keys, fingertip compression and hammer contacts as you play.

[![The seated Agile ONE SN at the band grand in the live teleoperation console](media/teleoperated-grand.jpg)](media/teleoperated-grand.mp4)

### Launch on another host

Use the branch's uv-managed Isaac Lab environment with CUDA, an EGL display driver and the pinned Newton build. Run `uv sync --locked` from the repository root for a new environment. Set `AGILE_MJCF` to the absolute path of your authorized Agile ONE SN full-hands Wuji `collision_profile_full_hands_wuji.xml` and keep the matching mesh tree beside it. The robot files are external to the repository. The loader reads the MJCF directly.

```bash
band=examples/demos/holiday_band
OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl uv run --no-sync --with 'websockets>=17.3' \
    python "$band/live_piano.py" --port 8767 --concert-mjcf "$AGILE_MJCF"
```

Wait for **Grand ready** and open the link above in Chrome or Chromium on that machine. Start with low speaker volume. The server accepts one player at a time on loopback. Select **Stop playing** before moving to another tab or device.

| Control | Robot action |
| --- | --- |
| Hover, then press and hold on the rendered keys or the full keyboard strip | Reach, lower and hold the playing finger. Use two touches to play both hands. |
| 1 through 7 | Play the left hand on C3 through B3. |
| A S D F G H J K L and semicolon | Play right-hand white keys from C4. W E T Y U O P play the black keys. |
| Z and X | Shift the right-hand typing range by one octave within C4–C8. |
| Finger drive, Shift or pen pressure | Change the stroke speed and depth. Hold Shift for a soft stroke. |
| Space and Tab | Rotate the right ankle for sustain or the left ankle for sostenuto. Hold the matching pedal button for the same action. |
| Stage, Player, Overhead and Pedals | Switch cameras without stopping the simulation. Drag outside the keys to orbit, scroll to zoom and double-click to reset. |
| Escape | Release both hands and feet. |

**Try Jingle Bells.** Play `D D D  |  D D D  |  D G A S D`. Hold the third and sixth notes longer. Add a left-hand **1** on the first beat and **5** on the third. The recording uses browser input and the streamed microphone signal. The live server has no score or playback track.

**Try the pedals.** Play **D**, hold Space, release **D** and listen to the tail. Repeat without Space. For selective sustain, hold **D** until the key dips, engage Tab, release **D**, then tap **1**. E4 continues ringing after C3 damps. The pedal view shows both feet, and the pedal buttons show measured contact load and rail engagement.

### What you control

- The robot plays one note per hand. The left index covers A0–B3 and the right covers C4–C8. The latest held key on each side wins. Allow time for travel, especially across several octaves. A very short or light press can miss. The two hands can sound together and the dampers allow earlier notes to ring.
- This is assisted teleoperation. At startup, inverse kinematics fits fingertip poses to the physical key surfaces. The controller uses measured joint positions, velocity, inertia and tactile feedback to lift, traverse and press. It applies bounded joint torques. The input never writes a key angle, hammer impulse or audio sample.
- The band cabinet, bench, stage, heel support, two pedal treads and 88 independent actions share the scene with the seated robot. The cabinet and pelvis are anchored. The contact model includes the ten distal finger meshes and the shoes' sole capsules. The two playing fingertips carry 5 × 5 Newton tactile arrays. Foot loads come from solved contacts. Other fingers hold their posture. Whole-body self-collision, seated balance and independent ten-finger control are outside this setup.
- Isaac Lab advances Newton MJWarp at 800 Hz for the full robot, with 200 Hz control and 48 kHz acoustics. The driving-point mass and string response use that mechanical time step. The renderer reads solved joint coordinates and action transforms at up to 25 frames/s. MuJoCo supplies forward kinematics and EGL rendering. Only Newton advances the articulated scene.
- The keyboard highlights measured key dip. The hand labels identify the current reach targets. Each grid retains peak tactile compression during the stroke. Contact force is the most recent 20 ms peak on the targeted key. The footer reports hammer-to-wire force separately. Both pedals use the robot's feet.

## Other piano stations

[Watch the isolated action and single-hand close-up](media/live-piano.mp4) · [Listen to the force and pedal comparison](media/live-piano-comparison.flac) · [Key measurements](media/live-piano-measurements.json) · [Single-hand measurements](media/live-piano-agile-measurements.json)

The earlier diagnostic modes remain available. Use the isolated instrument for arbitrary chords and the single-hand station for a close-up of one octave.

![C major with sustain, measured key travel, skin compression and microphone signal](media/live-piano.jpg)

### Isolated action


Use this branch's uv-managed Isaac Lab environment on a CUDA machine with the pinned Newton build. From the repository root, run `uv sync --locked` if the environment is new. Use a current desktop Chrome or Chromium browser on the host. The first launch can take a while to compile GPU kernels.

```bash
band=examples/demos/holiday_band
OPENBLAS_NUM_THREADS=1 uv run --no-sync --with 'websockets>=17.3' \
    python "$band/live_piano.py"
```

Once the terminal prints **Grand ready**, open [the console](http://localhost:8765/) and select **Start playing**. Start at low speaker volume. All 88 keys remain in the scene as you change register.

| Control | Action |
| --- | --- |
| A S D F G H J K L and semicolon | Play white keys, starting on middle C in the opening register |
| W E T Y U O P | Play the intervening black keys |
| Z and X | Move the keyboard down or up an octave |
| Up and down arrows or Drive slider | Set the next press force |
| Hold Shift while pressing a key | Request 55% of the selected drive |
| Pointer or multitouch | Press, slide or play chords on the displayed keys |
| Pressure-sensitive pen | Set force continuously with pen pressure |
| Space or right pedal button | Hold sustain |
| Tab or left pedal button | Hold sostenuto |
| Escape | Release all inputs |

A computer keyboard reports switches. The force slider and Shift supply a drive request in newtons. The key can experience a much larger peak reaction when a moving fingertip meets it. Watch **Peak load** and **Wire load** to see the difference. The bars show current travel and contact, with markers and numbers for peaks on the last selected key. The heatmap holds the peak compression of each taxel during that press.

- **Try the action.** Set 0.8 N and press A. The key moves and registers touch, yet the hammer can fall short of the wire. Release and compare 2 N with 6 N.
- **Try sustain.** Play A, D and G together and release. Repeat while holding Space. Release Space during the tail.
- **Try sostenuto.** Hold A until the key is down, then hold Tab. Release A. Play and release H. The earlier C rings as the later A damps. The counter shows how many key-lifted dampers the rail caught.
- **Try the opening of Jingle Bells.** Play `D D D  |  D D D  |  D G A S D`. Hold the third and sixth notes longer. There is no score reader or automatic accompaniment in this server.

### Single-hand close-up

Use an authorized full-hands Wuji MJCF and its matching mesh directory. The asset is external to this repository. Set `AGILE_MJCF` to the absolute path of `collision_profile_full_hands_wuji.xml`. The live camera uses EGL.

```bash
OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl uv run --no-sync --with 'websockets>=17.3' \
    python "$band/live_piano.py" --port 8766 --agile-mjcf "$AGILE_MJCF"
```

Open [the Agile console](http://localhost:8766/). Use one key at a time from C4 to C5. Allow about half a second per note, with time to release and travel. A short tap can miss. The maximum drive request in this mode is 5.5 N. Stop playback on the other console to avoid competing for GPU time.

The base and unused joints are fixed. The seven right-arm joints and four index joints move under bounded motor torques. The controller uses measured joint state, the arm inertia and the fingertip Jacobian. It lifts before crossing the keyboard and brakes near the keybed. The five native distal meshes can collide with the keys. The playing index has a tactile array on its own convex skin. The other fingers retain their posture. An independent renderer displays the measured robot coordinates and Newton key transforms at up to 16.7 frames/s. The two pedals use separate foot plungers in both modes.

## WebXR controllers

Use a browser with immersive WebXR and two tracked controllers. Select **Start playing**, then **Enter XR**. The button is visible when the browser advertises an immersive VR session. Aim at a key and squeeze the trigger for force. The left grip presses sostenuto and the right grip presses sustain. These are controller rays on a virtual piano panel. Optical hand tracking and physical haptic output are outside this implementation.

The server only listens on loopback. On an Android-based headset with USB debugging already enabled and authorized, forward the local port with `adb reverse tcp:8765 tcp:8765` and open `http://localhost:8765/` on the headset. Use 8767 for the seated robot or 8766 for the single-hand session. The seated station shows the live camera and the full keyboard together. Aim at the strip to pre-position a hand before squeezing the trigger. Browser testing covered emulated poses, trigger, grip and release. Headset tracking, comfort and device audio still need hardware validation.

## From force to the speakers

1. **Input and contact.** Every 5 ms, the host reads a bounded force request. In the default mode a spring-return slider pushes each selected key through a compliant spherical tip. The two foot plungers push the pedal treads. The two earlier stations run Newton MJWarp six times per block at 1,200 Hz. The seated station uses four steps per block and drives the actual fingers and feet. The force history comes from the solved constraints, including impacts shorter than a display frame.
2. **Touch feedback.** Newton `SensorTactile` samples 5 × 5 skin locations at 200 Hz against the corresponding hydroelastic signed-distance surfaces. A resolved depth reduces the next drive by 900 N/m times peak compression, down to zero. Compression and solver contact load in newtons have separate displays. MJWarp solves the mechanics, and the tactile pressure balance estimates deformation at the resulting pose. Unresolved taxels are excluded from feedback.
3. **Action.** Key hinge rotation raises a pivoting jack. A unilateral let-off cam frees the hammer near the top of the stroke. A compliant backcheck can catch the returning hammer. Each hammer can excite only its matching wire contact port. The key number selects a reach target or, on the isolated instrument, a plunger. A key command never starts an audio voice or selects an audio sample.
4. **Wire.** Each key has a finite-mass driving point and 14 damped, slightly inharmonic string modes. The scale uses the concert model's speaking lengths, linear densities, 520 N nominal tension and strike position. A custom Warp kernel in the Newton substep callback integrates the damped oscillators at 48 kHz under the measured hammer load. It projects their free displacement back into the next Newton contact solve. Transverse slope at the bearing produces bridge force. Ultrasonic modes contribute to mechanical compliance and are excluded from radiation.
5. **Pedals.** Key motion lifts individual dampers. Pedal angles engage the rails at 0.075 rad and release them below 0.053 rad. Sustain lifts all dampers. Sostenuto catches only those already lifted by keys at engagement. Closing a damper adds 33 per second to the modal decay rate. The top register from F♯6 has no dampers. These are reduced mechanical linkages with two damping states. There is no continuous half-pedaling or una corda pedal.
6. **Soundboard and air.** Bridge loads drive a reduced orthotropic spruce plate with 20 radiating modes represented by Newton generalized masses. A separate Newton semi-implicit solver advances them at 48 kHz. The local bridge response and plate acceleration radiate to two receiver positions using distance attenuation and propagation delay. A fixed microphone filter and output limiter protect playback. Soundboard radiation is one-way. The model does not solve a room wave field, sympathetic coupling between courses, separate detuned unison strings or pedal mechanism noise.
7. **Playback.** A local WebSocket carries interleaved 48 kHz float PCM and telemetry. The AudioWorklet starts with 40 ms of queued audio and increases that after a gap. Hardware and browser buffering add latency. The console reports queue depth and underruns. The diagnostic stations also report compute throughput relative to simulated time. A ratio below 1× means the host cannot keep pace. An exclusive player lease, focus-loss release and 600 ms command timeout prevent stale held commands. Stop audio to disconnect. The simulation settles for four seconds and then idles. Ctrl+C stops the server.

## Repeat the checks

```bash
OPENBLAS_NUM_THREADS=1 uv run --no-sync python "$band/check_live_piano.py" \
    /tmp/concert-check --concert-mjcf "$AGILE_MJCF"
OPENBLAS_NUM_THREADS=1 uv run --no-sync python "$band/check_live_piano.py" /tmp/grand-check
OPENBLAS_NUM_THREADS=1 uv run --no-sync python "$band/check_live_piano.py" \
    /tmp/agile-check --agile-mjcf "$AGILE_MJCF"
```

The [seated robot check](media/teleoperated-grand.json) runs in one continuous scene. It verifies a silent reach across the keyboard, the two end keys together, a return to adjacent B3 and C4, then a chromatic sweep out to both ends. All 88 keys produced the requested hammer contacts without extra pitches in this test. Both fingertips registered compression. Soft and firm E4 measured 329.75 Hz, with a 2.36× increase in RMS amplitude. The right pedal extended the tail and the left pedal held the earlier E4 while the later C3 damped.

The seated robot check ran at 1.26× real time after warm-up on an RTX PRO 6000 Blackwell without the viewer. The [browser recording](media/teleoperated-grand.mp4) shows the paced session with four camera views. The browser reported zero audio underruns during that take. This measures the tested host and session. Emulated XR input covered aiming, trigger, grip and release.

The diagnostic writes `comparison.wav` and `measurements.json`. Its inputs are actuator requests. The console never reads these files. The [lossless comparison](media/live-piano-comparison.flac) starts with 0.85 seconds of intentional silence for pedal-only and subthreshold tests. It then plays soft and firm C4, dry and sustained C4, a selective sostenuto test and a chord. The [screen recording](media/live-piano.mp4) uses browser key events and the streamed PCM. The second half shows the Agile hand playing the opening phrase.

On an RTX PRO 6000 Blackwell, the isolated instrument check measured 1.43× real time after warm-up and the earlier single-hand check measured 1.12×. Each was run separately. For C4, 2 N and 6 N drive produced 3.13 N and 9.77 N peak hammer loads. The measured peak frequency stayed at 261.75 Hz and the RMS amplitude increased by a factor of 3.01. The sustained tail had about 336 times the dry RMS in the same 300 ms window. All 13 Agile test notes struck their requested wires. These measurements characterize this simulation and GPU. They do not establish calibration against a specific acoustic grand, real robot safety or deployment readiness.
