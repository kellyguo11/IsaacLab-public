# Agile ONE SN learns one instrument at a time

[Watch the piano](../../media/solo-piano.mp4) · [Drum kit](../../media/solo-drums.mp4) · [Violin](../../media/solo-violin.mp4) · [Viola](../../media/solo-viola.mp4) · [Cello](../../media/solo-cello.mp4)

Start with the piano. The first 3.6 seconds show one successful C4 at one-eighth speed, with audio at its original pitch. The fingertip first loads the key **38.3 ms before the note**. The key launches the hammer and the hammer reaches the wire exactly on the beat. That earns **+1 point**. The hammer delivers **5.62 mN·s** against a **4.79 mN·s** goal, reducing the note reward to **+0.92**.

The amber row is the score. Read it at the white line. The lower row shows what happened. A circle marks the sounding key, drum or string. The blue trace shows the last 250 ms of contact, with the peak in newtons and a vertical marker at sound onset. The plot rescales to the local peak. Compare the numerical values across strokes. On the piano, the graph measures fingertip load and the reward measures the subsequent hammer impact. On strings, listen for the note when the finger releases. On the kit, the stick head must actually reach the drum or cymbal.

| Film time | What to look for |
| --- | --- |
| 0–3.6 s | Follow a single note from motion through contact to the reward. |
| 3.6–6.33 s | Before strike practice, the arm stays quiet and the first three cues pass silently. |
| 6.33–13 s | After 32 trials, watch for wrong notes, extra taps and missed cues. |
| 13–25.27 s | The frozen policy plays the entire [changing-tempo exercise](../../scores/motor-sight-reading.mid) at 84, 108, 138 and 168 BPM. |
| Last 3 s | Compare the same first eight written notes for all three policies. |

## From trial and error to joint torques

* **What is provided.** A fixed workstation and instrument location, a neutral pose, a MIDI parser, score clock, reward, motor limits and a policy structure. The first and second violin use identical weights. All stations are independent. The older IK-based concert path remains available separately.
* **Learning to rest.** The robot tries random joint torques in Newton and fits the local change of speed. Quadratic Bellman backups on those transitions learn stabilizing feedback near the starting pose. This is a learned linear feedback controller with a designed idle objective.
* **Learning to play.** All note weights start at zero. The learner tries random torque coefficients and credits the actual receiver it excited, including accidental discoveries. It keeps the best coefficients for each achieved pitch and intensity, then perturbs those weights to improve the reward. No song, demonstrated trajectory, IK target, reference stroke, joint tracking servo or previous arm policy enters the search. This is reward-based policy search with hindsight labeling. It does not learn notation, a model of human musicians or a general movement planner.
* **Inputs and outputs.** Every 1/1,200 s, the policy reads seven relative arm angles and velocities plus the pitch, velocity and relative onset time of nearby notes. It uses the closest of three velocity levels (0.28, 0.60, 0.92) and seven overlapping cubic time features centered from −100 ms to +50 ms. The learned time weights and proprioceptive feedback sum to seven bounded shoulder, elbow and wrist torques. There is no song identifier or per-bar control sequence. The parser applies tempo changes and adds an 800 ms count-in. Durations and pedal events are parsed but do not control this policy.
* **Drum grip.** A free six-degree-of-freedom collared stick starts in the hand. The reset uses the previous [handover registration](../agile-score/training/grip.json) and a partially closed starting pose. A fresh cross-entropy search learns 20 bounded finger torques from finger angles and speeds under randomized arm disturbances. There is no stick attachment. This covers retention after handover, with no table pickup or recovery after a drop. Playback fails if the grip center moves over 50 mm from its registration.
* **Scope.** The Agile right arm is mounted at a fixed station. The other joints are fixed, including the playing fingers on piano and strings. Hand collision geometry covers the native fingertip skins on those stations and the hand meshes on drums. The policy receives neither camera images nor tactile arrays. Solved contact forces provide training feedback and audio. These are single-effector exercises without whole-body balance, full collision validation, or hardware transfer.

## How a physical event becomes a sound and a reward

Newton's GPU `SolverMuJoCo` uses MJWarp with the implicitfast integrator. All motors and mechanics advance at 1,200 Hz. The piano station has 15 keys with pivoting jacks, hammers, backchecks and a lumped wire impedance. A plucked string has one compliant contact coordinate. Drumheads and the ride use separate moving contact surfaces. The camera replays the solved joint states and free stick pose, using forward kinematics for the visible model. These close-ups are simulation replays.

For each receiver, contact samples above 0.035 N separated by at most 55 ms form one event if their total impulse reaches 0.08 mN·s. The first sample triggers a struck note. The first tick after release triggers a pluck. These same groups feed both scoring and 48 kHz offline modal audio. Each physical voice has its own resonances. Impulse sets amplitude and brightness. Piano key return damps the wire. The solo pluck mix adds 3.25/s of decay and boosts the fundamental by 1.65 to reduce masking. There is no backing track, score-triggered sample or microphone feedback into the mechanical solver.

The evaluator pairs a written cue with the closest unused event on the same voice within 120 ms. A match within ±35 ms earns +1 point. Early, late, missing and extra notes cost one point each. A wrong surface can therefore cost both a miss and an extra. For matched sounds the displayed reward is

```text
point − |timing error| / 35 ms − 0.5 × |ln(measured impulse / requested impulse)|
```

Misses and extras each receive −1 reward. Requested impulse is normalized MIDI velocity times 8, 80, 35, 45 or 75 mN·s for piano, drums, violin, viola or cello. The training objective also penalizes extra attacks, fast or abrupt joint motion and stick slip. A green point can go with a low reward if the note is too loud or soft.

## Inspect a take

Each folder contains the three weight snapshots, the initial search history and all three filmed recordings. For example, compare the piano's [written notes and judgments](piano/takes/final/performance.json) with its [raw trace](piano/takes/final/trace.npz) and [decoded audio](piano/audio.json).

* At time `t` seconds in the take, `force[round(t * hz)]` contains normal loads in newtons, in `pitches` order. On piano the hammer columns come first, followed by the fingertip loads on each key.
* Row `i` of `q` and `torque` is the end of the block at `(i + 1) * stride / hz`, sampled at 200 Hz. The first seven positions are the motor angles in radians. The seven effort columns are the arm torques in N·m. The drum recording also includes the 20 finger positions, free stick translation and orientation, instrument states, and a separate `slip` series in metres.
* Add 13 s to a final-take event time to locate it in the MP4. The first piano C4 is at 13.800 s and also plays at 1.600 s in the opening close-up.


## Repeat the experiment

Use the Newton CUDA environment and the licensed Agile ONE SN full-hands Wuji asset with its meshes. Set `agile_mjcf` to the path of `collision_profile_full_hands_wuji.xml` at revision `a6d31fae7f62a0178f5a35de4011c542995e6b8e`. The recorded runs used an RTX PRO 6000 Blackwell, Python 3.12, Newton 1.9.0.dev0, MuJoCo Core and MJWarp 4.1.0, Warp 1.20.0, Mido 1.3.3, Pillow and imageio-ffmpeg. Run from the repository root.

```bash
band=examples/demos/holiday_band
run=(uv run --no-sync python)
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
role=piano
weights="$band/policies/motor/$role"
out="logs/solo/$role"
score="$band/scores/motor-sight-reading.mid"
"${run[@]}" "$band/motor_recital.py" "$role" "$agile_mjcf" "$out" --scores "$score" \
    --limit 8 --weights "$weights/000.npz" "$weights/trial-032.npz"
"${run[@]}" "$band/motor_recital.py" "$role" "$agile_mjcf" "$out" --scores "$score" \
    "$band/scores/jingle-bells-pizzicato.mid" "$band/scores/hot-cross-buns-pizzicato.mid" \
    "$band/scores/saints-backbeat.mid"
take="$out/motor-sight-reading"
"${run[@]}" "$band/motor_film.py" "$role" "$agile_mjcf" "$out/solo.mp4" "$take"/{000,trial-032,final}
"${run[@]}" "$band/motor_listen.py" "$out/solo.mp4" "$take/final"
```

For another instrument change `role`. To film the exact recorded take, set `take="$weights/takes"` before rendering. To perform a different monophonic MIDI file, pass its path to `--scores` and select its one-based channel with `--channel`. The included scores assign piano and quartet to channels 1 through 5 and percussion to channel 10. By default the drum station selects only the snare, tom and ride part. An explicit channel must contain only playable pitches. To test the second violin part, use `violin` with `--channel 3`.

For fresh training, each of the following commands starts with independent random experiments. A training attempt in the film counts one proposed strike or release, including repetitions during refinement. The quiet-posture experiments and grip search precede the zero-strike checkpoint. The 32-attempt checkpoint uses just the first 32 observations from the first parallel batch. Random search and GPU contact order can produce different runs. Use the saved weights and traces for comparisons.

```bash
for role in violin viola; do
    "${run[@]}" "$band/motor_policy.py" "$role" "$agile_mjcf" "logs/train/$role" --worlds 192 --seed 37 --generations 32
done
"${run[@]}" "$band/motor_policy.py" cello "$agile_mjcf" logs/train/cello --worlds 192 --seed 83 --generations 32
"${run[@]}" "$band/motor_policy.py" piano "$agile_mjcf" logs/train/piano --worlds 192 --seed 83 --generations 48
"${run[@]}" "$band/motor_refine.py" "$agile_mjcf" logs/train/piano/piano-048.npz logs/train/piano/final.npz \
    --rounds 8 --seed 442
"${run[@]}" "$band/motor_policy.py" drums "$agile_mjcf" logs/train/drums --worlds 128 --seed 43 --generations 16
"${run[@]}" "$band/motor_refine.py" "$agile_mjcf" logs/train/drums/drums-016.npz logs/train/drums/refined.npz \
    --rounds 14 --seed 773
"${run[@]}" "$band/motor_endurance.py" "$agile_mjcf" logs/train/drums/refined.npz logs/train/drums/mixed.npz \
    --seed 389 --worlds 224 --length 32 --initial logs/train/drums/drums-016.npz
```

The pianist replays each proposed response four times at randomized intervals. For drums we also select finger pressures and arm weights together over a mixed 32-note exercise. The final drum checkpoint uses 2,048 initial trials, 8,064 repeated strokes and 7,168 mixed strokes. The included training JSON records the initial search. The snapshot weights include the later updates. One longer initial search stopped on a contact solver warning after the saved 16th generation. The retained generation and final performance runs completed without that error. The piano backcheck was updated after fitting to preserve contact at CUDA block boundaries. The filmed piano takes and evaluation use that update.

## Results on four scores

Each cell lists on-time hits / written cues, then any extra sounds. Counts cover the part assigned to this station. All four scores were used for evaluation or debugging. They never enter the parameter updates. These are development results, with no claim of unbiased performance on arbitrary music. See the [measurements and checkpoint hashes](validation.json).

| Instrument and supported pitches | 84–168 BPM | Jingle Bells | Hot Cross Buns | When the Saints Go Marching In |
| --- | ---: | ---: | ---: | ---: |
| Piano, nine white keys A3–B4 | 20 / 20 | 51 / 51 | 17 / 17 | 8 / 8 |
| Violin I, G3 D4 A4 E5 | 20 / 20 | 16 / 16 | 8 / 8 | 8 / 8 |
| Violin II, same weights | 20 / 20 | 16 / 16 | 8 / 8 | 8 / 8 |
| Viola, C3 G3 D4 A4 | 20 / 20 | 16 / 16 | 8 / 8 | 8 / 8 |
| Cello, C2 G2 D3 A3 | 20 / 20 | 19 / 19 | 8 / 8 | 8 / 8 |
| One stick, snare 38, floor tom 45, ride 51 | 17 / 20 + 4 extra | 28 / 37 + 1 extra | 6 / 8 + 1 extra | 4 / 4 + 2 extra |

The four pitched solos had no extra notes. In the tempo exercise, median measured impulses for soft, medium and loud cues were 3.17, 5.51 and 6.39 mN·s on piano and 9.82, 20.99 and 32.11 mN·s on violin. The pianist compresses the requested dynamic range. A timing point does not certify precise dynamics.

The drummer retained the stick in all four selected runs. Its grip center moved up to 8.4 mm. It hit 55 of 69 written cues with eight extras for +33 game points, but its cumulative note reward was −43.34. Several snare strikes were much too strong. The first attempt in the final exercise actually hits the tom instead of the requested snare. The film keeps this mistake. The opening slow-motion example isolates the first successful tom hit. A further round of mixed practice reduced accuracy to 53 of 69 with nine extras, so the shipped weights are from the previous round.

The audio check decodes each MP4 and searches MIDI 34–82 for the strongest harmonic series after each final-take contact. All 80 pitched notes matched their receivers. For the kit, the check reports spectral centroids instead of assigning a pitched note. These measure brightness and can include overlapping sounds. Timbre and perceptual realism still need a listening comparison with real instruments.

The [drum recording](drums/audio.json) had median spectral centroids of 712 Hz for the snare, 158 Hz for the tom, 1554 Hz for the ride.

The string parts use open-string pizzicato. The pianist plays a single line. Polyphony, black-key technique, note-length control, pedals, bowing, stopped pitches, left-hand drums and kicks remain outside this experiment. The score reader rejects overlapping notes and unsupported pitches on the selected part. Very fast repeats can merge under the 55 ms contact rule. New scores can still fail at any tempo.
