# Agile ONE SN score policies

This directory preserves the six-policy experiment at `c3a3d8dece`. Both violin desks now default to the [shared violin policy](../shared-violin/README.md). Use the earlier commit to reproduce its independent violin training runs.

Each of the six players has a separately trained score-conditioned policy. The drummer also uses a learned Wuji Hand 2 grasp. Training uses synthetic note exercises and Newton contact rewards. The learners use zero demonstrations, zero G1 weights and zero recorded joint targets. All evaluations run the frozen policies on a common MIDI clock in independent, pelvis-mounted instrument stations.

[Listen to the Jingle Bells evaluation](jingle-bells.mp3). The stereo recording includes only the parts played by the six learned policies.

## Jingle Bells evaluation

All 155 notes in the six supported parts produced a matching contact or release, with zero extras. This arrangement also writes 26 left-hand drum hits, 16 kicks, two sostenuto intervals and six sustain intervals. These are outside the trained parts. The drummer retained the stick throughout the 37 right-hand strokes, with 15.6 mm peak displacement relative to the registered grasp.

| Part | Matched / written | Median absolute mechanical timing error |
| --- | ---: | ---: |
| Piano | 51 / 51 | 0.84 ms |
| Right-hand drums | 37 / 37 | 2.87 ms |
| Violin I | 16 / 16 | 0.59 ms |
| Violin II | 16 / 16 | 0.34 ms |
| Viola | 16 / 16 | 0.30 ms |
| Cello | 19 / 19 | 0.84 ms |

Across the 47 Jingle Bells score onsets shared by two or more covered players, the median spread between the earliest and latest mechanical event was 1.67 ms and the maximum was 8.33 ms. The same frozen weights matched all 49 supported notes in Lightly Row, 44 in When the Saints Go Marching In and 57 in Hot Cross Buns. The fourth score was first evaluated after the per-string calibration. There were zero extra events across the four scores.

For repeated notes, the median quiet/accented impulses were 10.2/32.5 mN·s on violin I E5, 14.6/26.3 on violin II G3, 13.7/39.8 on viola C3, and 25.1/64.2 on cello C2. The quiet group uses normalized MIDI velocity at or below 0.45 and the accented group uses velocity at or above 0.70.

## From a score to an actuator

| Component | Inputs | Outputs |
| --- | --- | --- |
| MIDI reader | Synchronous MIDI, tempo map, channel, note-on/off, velocity | Monophonic events per effector with pitch, onset and end in seconds, and velocity divided by 127. The shared clock includes an 800 ms count-in. |
| Learned playing policy | Instrument checkpoint and normalized velocity. The calibrated quartet also takes the MIDI pitch to select one of four learned string-specific tables. | Interpolates between three learned rows at velocities 0.28, 0.60 and 0.92. In the refined checkpoints each row gives a time scale in seconds, signed onset advance in seconds, and five independently optimized Cartesian offsets in metres along the instrument normal. Inputs outside the anchor range clamp to the endpoint. |
| Spatial controller | MIDI pitch, instrument geometry, anatomical contact frame, neighboring notes, stroke phase | Selects a playable key, drum surface or open string. Interpolates the five learned offsets at phases −2, −1, 0, 1 and 2 using a shape-preserving cubic, returning to the hover height at phases ±3. Maps the resulting path to seven right-arm angles at 120 Hz. The drummer also corrects the aim from the measured mallet-head position relative to the wrist. |
| Motor controller | Position, velocity and acceleration references, measured joint positions and velocities, generalized inertia, bias, passive forces and native effort limits | Bounded generalized joint efforts at 1,200 Hz in Newton MJWarp. The seven moving axes are shoulder pitch/roll/yaw, elbow, and wrist roll/pitch/yaw. Other joints track the workstation posture. The drum fingers use implicit position drives. |
| Learned grasp | Registered right-hand drumstick handover | Eight angle parameters expand to 20 right-finger targets in radians. The thumb has four independent angles. Each of the four long fingers uses the same four flexion/abduction parameters, clipped to its own native limits. Two more numbers specify the initial lateral and vertical grip coordinates in the wrist frame, in metres. The stick has six free degrees of freedom. |

Pitch selects a physical target through inverse kinematics. For the quartet, pitch also selects the learned action table for that individual string. The piano and drums share their velocity tables across playable targets. Note-offs and piano pedal controllers are parsed. The playing policies currently use onset and velocity and the duration of a stroke follows the policy. A clock and explicit neighboring notes supply timing and anticipation. The policies have no recurrent state, images, microphone input, pressure-map input, or learned score reader. Actual contact is measured to train and assess them. The native robot has 31 body joints and 20 joints per hand. The pelvis and string cases use station fixtures and the training stations use selected playing-surface collisions.

| Role | Playable voices | Physical event used for reward |
| --- | --- | --- |
| Piano | C4, D4, E4, F4, G4 on the full 88-key grand | First hammer-to-wire load on the matching string |
| Drums, right hand | Snare 38, floor tom 45, ride 51 | First mallet-head contact on the matching drum or plate |
| Violin I and violin II | G3, D4, A4, E5 for each violin | Fingertip release from the matching compliant open-string port |
| Viola | C3, G3, D4, A4 | Same release measurement, own instrument geometry and tuning |
| Cello | C2, G2, D3, A3 | Same release measurement, own instrument geometry and tuning |

## What the search learns

1. The initial contextual-bandit search tries nine stroke depth/width combinations for each of three velocities. Three repetitions give 81 synthetic notes per musician, with randomly sampled playable pitches.
2. A second 81-note search per player uses the first-stage policy to initialize a five-knot stroke. Eight random proposals can vary the knots independently. A ninth preserves the initialization. The best mean reward at each velocity determines the stroke profile, and the median measured mechanical timing residual adjusts the onset advance. This produces an asymmetric approach and release when the selected knots favor one. The clock, IK, transfer between targets, hover, and joint servo are engineered.
3. Each matching event earns `2 − abs(timing error)/0.12 − 0.45 × abs(log(measured impulse / target impulse))`. A miss costs 3 and an extra event costs 1. Measured impulse is the integral of absolute contact load in N·s. The target is velocity times 0.008 for piano, 0.08 for drums, 0.035 for violin, 0.045 for viola and 0.075 for cello.
4. The quartet has a third contextual-bandit stage. On each physical string, 21 candidate profiles vary the three learned strokes over seven excursion scales. Two repetitions per candidate give 168 additional synthetic notes per instrument. Only clean, repeatable releases qualify. Three actions in order of measured impulse are selected against the soft/medium/loud impulse targets, with penalties for timing deviation and an adjacent impulse ratio below 1.35. Each string gets its own timing corrections. Each quartet checkpoint therefore stores a 4 × 3 × 7 table.
5. The separate cross-entropy grasp search tests native finger configurations on free handovers, starting the hand at 82% of each candidate closure. It pulses the head vertically and laterally, scores maximum translation plus 0.045 metres per radian of shaft rotation, and tests perturbations of up to 1 mm on each registration axis. Playback ends a drum episode once relative translation exceeds 50 mm. Both pickup from a table and recovery from a dropped stick are outside this controller.

An event requires normal load greater than 0.035 N and at least 0.00008 N·s of impulse. Contacts on the same voice separated by at most 55 ms are grouped. Grading pairs each measured event with at most one same-pitch score note within ±120 ms and reports extras, median timing error and drumstick slip. This measures mechanical note production. Microphone pitch, auditory quality, bowing, left-hand fingering, piano pedaling, left-hand percussion, kick, inter-robot collision and hardware transfer require separate evaluations.

## Reproduce

Use the checkout's Newton CUDA environment, the Mido MIDI dependency and the licensed full-hands Wuji MJCF with its mesh directory. These runs used Agile asset revision `a6d31fae7f62a0178f5a35de4011c542995e6b8e`. From the repository root, set `agile_mjcf` to the path to `collision_profile_full_hands_wuji.xml`.

```bash
band=examples/demos/holiday_band
policies="$band/policies/agile-score"
run=(uv run --with 'mido==1.3.3' python)
for role in piano drums violin_1 violin_2 viola cello; do
    "${run[@]}" "$band/agile_score_policy.py" play "$role" "$agile_mjcf" "logs/agile-eval/$role" \
        --weights "$policies/$role.npz" --score "$band/scores/jingle-bells-pizzicato.mid"
done
```

Each station writes its own `evaluation.json` and physics traces. To hear the six recorded parts, run the command below. The offline audition excites the concert radiation model with the measured hammer, mallet and fingertip forces and piano damper states. It sums the direct and reflected signals at two virtual microphones and applies one common gain. It never reads the score.

```bash
"${run[@]}" "$band/agile_audition.py" logs/agile-eval logs/agile-eval/jingle-bells.wav
```

Training the initial and refined pianist from scratch uses the following commands. All roles use these two stages. Each quartet player adds the calibration stage below. For the drummer, supply the trained `--grip` JSON during the initial stage. Refinement and deployment load the grasp from the checkpoint.

```bash
"${run[@]}" "$band/agile_score_policy.py" train piano "$agile_mjcf" logs/agile-piano/base --seed 713
"${run[@]}" "$band/agile_score_policy.py" refine piano "$agile_mjcf" logs/agile-piano/refined \
    --weights logs/agile-piano/base/piano.npz --seed 813
```

The frozen grasp was trained with 48 parallel worlds, 28 generations and seed 772. Each generation tests the nominal registration and two random perturbations per candidate. Retention uses a 5 N upward pulse or a 1.5 N lateral pulse at the mallet head for 13.3 ms. The initial and refinement seeds, respectively, are 713/813 for piano, 712/812 for drums, 701/801 for violin I, 702/802 for violin II, 703/803 for viola, and 704/804 for cello.

```bash
"${run[@]}" "$band/agile_grip_training.py" "$agile_mjcf" logs/agile-drums/grip.json \
    --worlds 48 --generations 28 --seed 772
"${run[@]}" "$band/agile_score_policy.py" train drums "$agile_mjcf" logs/agile-drums/base \
    --grip logs/agile-drums/grip.json --seed 712
"${run[@]}" "$band/agile_score_policy.py" refine drums "$agile_mjcf" logs/agile-drums/refined \
    --weights logs/agile-drums/base/drums.npz --seed 812
```

The calibration seeds are 901, 902, 903 and 904 in violin I, violin II, viola and cello order. For example, after training and refining violin I, run the following.

```bash
"${run[@]}" "$band/agile_score_policy.py" calibrate violin_1 "$agile_mjcf" logs/agile-violin/calibrated \
    --weights logs/agile-violin/refined/violin_1.npz --seed 901 --repeats 2
```

The [evaluation report](evaluation.json) lists per-score coverage, extra events, mechanical timing and excluded drum lanes. The [training records](training) contain the sampled actions and physical rewards.
