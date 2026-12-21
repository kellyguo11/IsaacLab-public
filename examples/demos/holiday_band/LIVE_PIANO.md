# Newton Piano Lab

[Watch the live console and Agile hand](media/live-piano.mp4) · [Listen to the force and pedal comparison](media/live-piano-comparison.flac) · [Key measurements](media/live-piano-measurements.json) · [Agile measurements](media/live-piano-agile-measurements.json)

Play an 88-key grand from a browser on the simulation host. Use the default instrument for chords or the optional Agile ONE SN for a close view of a real articulated hand model. Each session runs a fresh Isaac Lab scene. The console receives the simulated stereo microphone signal while you play.

![C major with sustain, measured key travel, skin compression and microphone signal](media/live-piano.jpg)

## Start playing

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

### Agile ONE SN with Wuji Hand 2

Use an authorized full-hands Wuji MJCF and its matching mesh directory. The asset is external to this repository. Set `AGILE_MJCF` to the absolute path of `collision_profile_full_hands_wuji.xml`. The live camera uses EGL.

```bash
OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl uv run --no-sync --with 'websockets>=17.3' \
    python "$band/live_piano.py" --port 8766 --agile-mjcf "$AGILE_MJCF"
```

Open [the Agile console](http://localhost:8766/). Use one key at a time from C4 to C5. Allow about half a second per note, with time to release and travel. A short tap can miss. The maximum drive request in this mode is 5.5 N. Stop playback on the other console to avoid competing for GPU time.

The base and unused joints are fixed. The seven right-arm joints and four index joints move under bounded motor torques. The controller uses measured joint state, the arm inertia and the fingertip Jacobian. It lifts before crossing the keyboard and brakes near the keybed. The five native distal meshes can collide with the keys. The playing index has a tactile array on its own convex skin. The other fingers retain their posture. An independent renderer displays the measured robot coordinates and Newton key transforms at up to 16.7 frames/s. The two pedals use separate foot plungers in both modes.

### WebXR controllers

Use a browser with immersive WebXR and two tracked controllers. Select **Start playing**, then **Enter XR**. The button is visible when the browser advertises an immersive VR session. Aim at a key and squeeze the trigger for force. The left grip presses sostenuto and the right grip presses sustain. These are controller rays on a virtual piano panel. Optical hand tracking and physical haptic output are outside this implementation.

The server only listens on loopback. On an Android-based headset with USB debugging already enabled and authorized, forward the local port with `adb reverse tcp:8765 tcp:8765` and open `http://localhost:8765/` on the headset. Use 8766 for the Agile session. Browser testing covered emulated poses, trigger, grip and release. Headset tracking, comfort and device audio still need hardware validation.

## From force to the speakers

1. **Input and contact.** Every 5 ms, the host reads a bounded force request. In the default mode a spring-return slider pushes each selected key through a compliant spherical tip. The two foot plungers push the pedal treads. Isaac Lab advances Newton MJWarp six times per block at 1,200 Hz. The force history comes from the solved constraints, including impacts shorter than a display frame.
2. **Touch feedback.** Newton `SensorTactile` samples 5 × 5 skin locations at 200 Hz against the corresponding hydroelastic signed-distance surfaces. A resolved depth reduces the next drive by 900 N/m times peak compression, down to zero. The panel reports compression in micrometers and solver contact load in newtons separately. MJWarp solves the mechanics, and the tactile pressure balance estimates deformation at the resulting pose. Unresolved taxels are excluded from feedback.
3. **Action.** Key hinge rotation raises a pivoting jack. A unilateral let-off cam frees the hammer near the top of the stroke. A compliant backcheck can catch the returning hammer. Each hammer can excite only its matching wire contact port. The key number selects a physical actuator. A key command never starts an audio voice or selects an audio sample.
4. **Wire.** Each key has a finite-mass driving point and 14 damped, slightly inharmonic string modes. The scale uses the concert model's speaking lengths, linear densities, 520 N nominal tension and strike position. A custom Warp kernel in the Newton substep callback integrates the damped oscillators at 48 kHz under the measured hammer load. It projects their free displacement back into the next Newton contact solve. Transverse slope at the bearing produces bridge force. Ultrasonic modes contribute to mechanical compliance and are excluded from radiation.
5. **Pedals.** Key motion lifts individual dampers. Pedal angles engage the rails at 0.075 rad and release them below 0.053 rad. Sustain lifts all dampers. Sostenuto catches only those already lifted by keys at engagement. Closing a damper adds 33 per second to the modal decay rate. The top register from F♯6 has no dampers. These are reduced mechanical linkages with two damping states. There is no continuous half-pedaling or una corda pedal.
6. **Soundboard and air.** Bridge loads drive a reduced orthotropic spruce plate with 20 radiating modes represented by Newton generalized masses. A separate Newton semi-implicit solver advances them at 48 kHz. The local bridge response and plate acceleration radiate to two receiver positions using distance attenuation and propagation delay. A fixed microphone filter and output limiter protect playback. Soundboard radiation is one-way. The model does not solve a room wave field, sympathetic coupling between courses, separate detuned unison strings or pedal mechanism noise.
7. **Playback.** A local WebSocket carries interleaved 48 kHz float PCM and telemetry. The AudioWorklet starts with 40 ms of queued audio and increases that after a gap. Hardware and browser buffering add latency. The footer reports compute throughput relative to simulated time, queue depth and underruns. A ratio below 1× means the host cannot keep pace. An exclusive player lease, focus-loss release and 600 ms command timeout prevent stale held commands. Stop audio to disconnect. The simulation settles for four seconds and then idles. Ctrl+C stops the server.

## Repeat the checks

```bash
OPENBLAS_NUM_THREADS=1 uv run --no-sync python "$band/check_live_piano.py" /tmp/grand-check
OPENBLAS_NUM_THREADS=1 uv run --no-sync python "$band/check_live_piano.py" \
    /tmp/agile-check --agile-mjcf "$AGILE_MJCF"
```

The diagnostic writes `comparison.wav` and `measurements.json`. Its inputs are actuator requests. The console never reads these files. The [lossless comparison](media/live-piano-comparison.flac) starts with 0.85 seconds of intentional silence for pedal-only and subthreshold tests. It then plays soft and firm C4, dry and sustained C4, a selective sostenuto test and a chord. The [screen recording](media/live-piano.mp4) uses browser key events and the streamed PCM. The second half shows the Agile hand playing the opening phrase.

On an RTX PRO 6000 Blackwell, the isolated instrument check measured 1.43× real time after warm-up and the Agile check measured 1.12×. Each was run separately. For C4, 2 N and 6 N drive produced 3.13 N and 9.77 N peak hammer loads. The measured peak frequency stayed at 261.75 Hz and the RMS amplitude increased by a factor of 3.01. The sustained tail had about 336 times the dry RMS in the same 300 ms window. All 13 Agile test notes struck their requested wires. These measurements characterize this simulation and GPU. They do not establish calibration against a specific acoustic grand, real robot safety or deployment readiness.
