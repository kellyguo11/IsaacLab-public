# Jingle Bells for grand piano, drum kit and string quartet

Six fixture-mounted Unitree G1 humanoids play the sixteen-bar Christmas refrain in C major at 112 BPM. The piano carries the melody. The drums play a backbeat, ride changes and tom fills. Two violins, a viola and a cello play staggered open-string pizzicato. All six play in the same Newton scene. The original two-player performance is preserved on `demo/newton-holiday-band` at `5885f73a02`.

## Record and listen

From this Isaac Lab checkout on a CUDA machine, run

```bash
uv run --extra video python examples/demos/holiday_band/play.py --movie --output logs/chamber-concert
```

Play `logs/chamber-concert/jingle-bells.mp4` for the camera cuts and the stereo audience recording. Each camera cut shows the relevant player’s estimated normal force and raw taxel map at the strongest sample in the preceding 250 ms. A second readout names the active instrument surface and shows compression in micrometres. Piano close-ups also show measured pedal angle, the captured pitches and the state of the 69 dampers. The bar number and written dynamic range from piano to fortissimo. Listen for the quiet opening, first tutti, quieter return at bar nine and crescendo into the ending.

`soft-and-strong.wav` isolates repeated notes from the concert. Each pair presents a soft stroke followed by a strong one, in the order E4, snare, hi-hat and kick. Within each pair the microphone position, radiation gain and instrument are identical. The comparison uses strokes nearest each group's median microphone level. The `dynamics` entries in `performance.json` give the clip times, median contact impulse and 100 ms microphone RMS for each group. Short rehearsals only produce comparisons for voices that have both dynamics. Plot these measurements across the whole piece with `uv run python examples/demos/holiday_band/plot_dynamics.py logs/chamber-concert`. The shaded interval in `dynamics.png` marks the quiet return beginning at bar nine.

Omit `--movie` for the interactive Newton viewer or use `--viz none` for an audio-only run. The stereo audio is reconstructed after the physics pass. `--seconds` trims a rehearsal. `--bpm` accepts 60–120. `--spacing` sets the distance between the piano and drum pelvis fixtures in meters. `--listener X Y Z` moves the fixed audience microphone pair. The first run fetches the pinned G1 models. An existing Menagerie checkout can supply them with `--robot-dir /path/to/mujoco_menagerie/unitree_g1`.

## Playing mechanics

* **Grand piano.** The keyboard runs from A0 through C8 at 23.5 mm white-key pitch. Every key has a hinge, a jack pivot, a unilateral let-off cam calibrated by a stationary button, a gravity-return hinged felt hammer and a horizontal string course. Individual key travel raises the modeled felt damper in the bass and middle registers. The compact grand has a bent rim, soundboard, bridge supports and an open lid. The player's index pad has nine Newton taxels on a 12 × 12 mm face. The estimated normal force relieves excess travel during a stroke. [Grand action](https://www.yamaha.com/en/musical_instrument_guide/piano/mechanism/mechanism003.html) · [Piano stringing](https://www.yamaha.com/en/musical_instrument_guide/piano/mechanism/mechanism004.html)
* **Drum kit.** The drummer plays snare, rack tom, floor tom, closed hi-hat, ride and kick. A 5 × 5 array of taxels follows the curved striking surface of each 30 mm mallet. Both tips and all five hand-played surfaces use Newton hydroelastic contact. A solid core backs each felt tip, and the model sums the forces on the core and felt at their center of pressure. Peak normal force within each 200 Hz control interval feeds back independently to the corresponding wrist. Crossing the accent-dependent limit triggers the rebound for that stroke. A third 25-taxel array on the kick beater feeds contact force back to the G1's right ankle. The ankle turns a hinged footboard and offset crank that swing the beater into the vertical kick head. The recording uses the signed solver loads and contact locations. [Newton tactile sensor](https://newton-physics.github.io/newton/latest/api/_generated/newton.sensors.SensorTactile.html) · [Jessica Yin's implementation](https://github.com/newton-physics/newton/pull/5733)
* **String quartet.** Each instrument has four independently resonant strings in standard fifths. The speaking lengths are 328 mm for the violins, 370 mm for the viola and 690 mm for the cello. A rigid fingertip pick with a compliant sensing cover sweeps across a string, unloads it and returns above it. The modeled pickup point lies 22% of the speaking length from the bridge. A fixture holds each body at a known pose. Open-string pitches, string length, tension and linear density determine the notes. [Violin strings](https://www.yamaha.com/en/musical_instrument_guide/violin/mechanism/mechanism002.html) · [Viola](https://www.yamaha.com/en/musical_instrument_guide/violin/structure/structure004.html) · [Cello](https://www.yamaha.com/en/musical_instrument_guide/violin/structure/structure005.html)

Rigid-body dynamics and contact run at 1,200 Hz. The score supplies stroke destinations, accent and timing to bounded robot joint controllers at 200 Hz. The wires feed their free displacement back to the Newton contact point. A drum or cymbal contact moves a local mass supported by the bearing edge. An elastic connection transfers force in both directions between this mass and the distributed modes. Each impact position selects the spatial mode weights. The audio pass reconstructs modal radiation at 48 kHz and includes the low-frequency pressure from acceleration of the moving drum surfaces. Instrument positions determine attenuation and arrival time at the two microphones, including the first floor and rear-wall reflections. Each instrument family uses a fixed radiation gain throughout the piece.

These are reduced-order physical instruments. A grand course has one equivalent vibrating wire, key-dependent damper loss and two soundboard resonances. The una corda pedal is visual hardware. The kit uses membrane modes, dispersive bronze-plate modes and a snare-side head driven by cavity pressure. The snare wires engage when that head traverses their individual clearances. The hi-hat stays closed. The quartet uses open strings with bridge and body resonances. Bow friction, stopped notes, sympathetic unison beating and room diffraction would require further modeling. Absolute microphone SPL and the nominal material parameters have not been calibrated to a measured instrument.

## Feet, picks and instrument surfaces

Two spring-return pedal levers sit under the pianist’s feet on a split extension. The right ankle works the sustain pedal, which lifts all 69 modeled dampers. The left ankle works the sostenuto pedal. Crossing its engagement angle captures the dampers already lifted by their keys. They stay lifted until the lever crosses its release angle. Subsequent notes retain their own key release. Each ankle relieves excess toe pressure while holding a phrase. A rigid backing carries tread loads under the compliant surfaces. The simulation uses measured joint angles for both the string losses and the microphone rendering. [Grand piano pedal mechanisms](https://hub.yamaha.com/pianos/p-acoustic/how-does-a-piano-work/)

At bars three and eleven, listen for E4 ringing underneath the next notes. At the ending, the right pedal lets the final C4 ring. Use `--pedals up` to run the controllers with both piano feet raised. In a scored take, `piano-pedals.wav` isolates piano excerpts wherever a pedal held released keys. Each excerpt plays twice, first with key-operated damping alone and then with the measured pedal states. Both renders use the same recorded hammer excitation, listener and gain. `piano-pedals.png` aligns toe load and lever angle with individual damper states. The same plotting command generates `contact-maps.png`, which shows the player and instrument at the same instant for six playing contacts.

| Location | Newton tactile arrays | Taxels per array |
| --- | ---: | ---: |
| Pianist’s index pad | 1 | 9 |
| Drum mallets and kick beater | 3 | 25 |
| Quartet finger picks | 4 | 72 around each sphere |
| Pianist’s two shoe soles and drummer’s kick sole | 3 | 25 |
| Grand key tops | 88 | 15 near the playing point |
| Hand-played drum surfaces and kick head | 6 | 49 near the strike point |
| Quartet string contact patches | 16 | 84 around four faces |
| Two piano pedal treads and kick footboard | 3 | 55 |

The 124 arrays contain 3,570 taxels and run at 1,200 Hz. The robot controller uses peak measured load over each 200 Hz control interval. The drummer’s ankle responds to the beater. The drummer’s sole and the instrument-side arrays provide independent observations. Instrument patches sample a specified area. Both sides include the raw depth and Newton’s per-taxel status flags in `telemetry.npz`. The instrument-side and player-side estimates can differ because of coverage, material stiffness and limited resolution. The quartet pick controllers use the sub-newton force estimate to relieve stroke depth during loading and release. The surface maps also cover the sides of each string contact patch as the pick slides free.

## Recorded performance

The 38.49-second CUDA recording matched all 227 scored attacks within 32.2 ms. Each registered a resolved Newton touch on the player and on its playing surface. Four additional contacts sounded, two on cello C2, one on violin II G3 and one on piano E4. The right mallet, drummer’s sole, violin I pick and viola pick reached their depth limit on some individual taxels. The raw telemetry preserves those flags. The receiving-side string readings peaked near 1.1 µm, within the 2 µm search tolerance. They identify contact, with limited precision on its magnitude. Absolute force estimates require bench calibration.

At 5.12 s and 22.26 s, the sostenuto mechanism caught E4. It held the released key’s damper for 1.92 s and 1.95 s respectively. All 69 dampers lifted together during six right-pedal phrases. In the first isolated comparison, the microphone level 80–180 ms after releasing E4 rose 12.8 dB with sostenuto. The corresponding increase during the first sustain phrase was 28.9 dB. Independent playback of both raised feet for 5.6 s left every damper under its key’s control.

Across repeated soft and strong attacks, median 100 ms microphone levels rose 6.1 dB on piano E4, 3.9 dB on the snare, 13.5 dB on the hi-hat and 3.0 dB on the kick. The master peaked at 0.833 on a full-scale amplitude of 1. Offline replay reproduced all 7,298 control updates across 52 motor axes. The earlier ensemble with visual piano pedals is preserved at `af76d7b1a9`.

## Inspect and replay

| File | Contents |
| --- | --- |
| `jingle-bells.wav` | Full stereo microphone capture, floating-point PCM |
| `soft-and-strong.wav` | Matched-instrument listening comparisons from the same take |
| `piano-pedals.wav` | Isolated key-only and pedaled piano comparisons |
| `performance.json` | Per-part score matches, extra contacts, onsets, impulses, measured dynamics and sensor limits |
| `telemetry.npz` | Signed contact and transmitted modal forces in N, world contact locations in m, raw taxel deformation in m, flags, drum and finger force estimates, instrument coordinates, damper states, robot targets and encoders in rad |
| `controller.json` | Score, joint names, full initial posture, stroke paths, release poses, fixture targets and asset revision |

The on-screen force is a taxel-based estimate integrated over the sampled skin. The separate Newton contact resultant can show brief peaks as the pad unloads. The take records depth-limited taxels, which bound the corresponding force estimates. Both measurements need bench calibration before they can set physical force limits.

An attack matches at most one expected event of the same pitch and instrument within 120 ms. The report groups closely spaced rebounds. All measured contact loads contribute to the audio, including contacts below the reporting threshold.

Replay the recorded tactile signals through the exported G1 motor mapping with

```bash
uv run python examples/demos/holiday_band/bench.py logs/chamber-concert
```

The bench player covers 52 motor axes across six G1s, including both pianist ankles and the drummer’s right ankle. It writes position targets into an application-owned Unitree HG command. Both pedal players need lower-body control authority. The hardware application supplies transport, gains, encoder monitoring, control-mode handover and motor limits. The default pelvis origins are fixed 793 mm above the stage. `controller.json` provides fixture locations and registration targets in stage coordinates. Dimensions for the cases, stroke surfaces, pads, picks and pedal linkage are in `instruments.py`, `players.py` and `lutherie.py`. [Unitree SDK arm mapping](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/example/g1/high_level/g1_arm7_sdk_dds_example.py)

Physical transfer needs matching fixtures and tooling, independent load-cell and displacement calibration of the playing interfaces, bench measurements of action travel and acoustic decay, and validation on the mounted robots. The simulation uses nominal G1 gains and open-source G1 inertias and geometry. A free-standing performance also requires a balance controller. [Pinned G1 asset and license](https://github.com/google-deepmind/mujoco_menagerie/tree/a03e87bf13502b0b48ebbf2808928fd96ebf9cf3/unitree_g1)
