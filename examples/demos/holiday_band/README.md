# Jingle Bells for grand piano, drum kit and string quartet

Six fixture-mounted Unitree G1 humanoids fitted with first-generation Wuji hands play the sixteen-bar Christmas refrain in C major at 112 BPM. The piano carries the melody. The drummer moves between the hi-hat, snare, toms and ride while keeping time with the kick pedal. Two violins, a viola and a cello complete the quartet. The bass shares the kick downbeat, the upper strings answer the piano, and all six players resolve together on the last downbeat. The original full-kit take simulates all six in one Newton scene with the quartet playing pizzicato. The original two-player performance is preserved on `demo/newton-holiday-band` at `5885f73a02`.

[Earlier conducted performance, 38.5 seconds](media/jingle-bells-ensemble-phrasing.mp4) · [Earlier recital staging](media/jingle-bells-recital.mp4) · [Compare frames from the two films](media/recital-comparison.jpg) · [Original bowed concert](media/jingle-bells-bowed-concert.mp4) · [All-pizzicato arrangement](media/jingle-bells-full-kit.mp4)

## Demonstration-free ensemble

The score runner loads six frozen musicians from `policies/demonstration-free-soft-dynamics`. Both violinists have a plucking policy and a bowing policy. All eight sets of weights descend from searches initialized from actuator limits and bounded playing parameters. The targets were randomized MIDI exercises. The training inputs contained **zero demonstrations**. Human motion, the earlier demonstration-trained weights and the concert performances were excluded from the training set. [Grasp and policy training](policies/demonstration-free/training.json) · [Ensemble qualification](policies/demonstration-free-qualified/audition.json) · [Tactile release training](policies/demonstration-free-release/training.json) · [Soft drum training](policies/demonstration-free-soft-dynamics/training.json)

* **Learning.** Episodic policy search varies the finger joints, contact depth, lateral position, speed and timing. Newton rollouts provide the reward through attack times, sounding pitch, unintended contacts, grasp retention and agreement on shared beats. Each desk has its own parameters. A common synthetic audition selected the checkpoint for each desk and estimated its attack latency.
* **Grasping and playing.** Each 20-joint Wuji hand closes on a free stick or bow. The tools start aligned inside the hands, with the fingers partly closed. The drum policy tracks the moving stick head during cross-kit travel. The bowed policies use the measured stop and bow-hair contact. On two randomized fourteen-note exercises, the second violinist matched 18 notes initially, 23 after phrase training and 27 after adjusting stopping force from fingertip feedback.
* **What is provided.** MIDI and MusicXML decoding, a common clock, pelvis fixtures, a score-relative movement basis, inverse kinematics and joint servos are engineered. A score sets the musical targets. Measured key, hammer, beater, string and bow motion generate the sound. The policies cover the playing ranges below. Score reading from an image, balance, picking tools up from a table, listening and adapting to another musician, and transfer to hardware have yet to be validated.
* **Ensemble physics.** All six robots and instruments share one Newton world for the pizzicato arrangements. In the bowed arrangements, the accompaniment and each bowed violin run in three Newton worlds on the same clock. Their physical recordings are mixed at the audience microphones.

From the repository root, play the sixteen-bar refrain with either string arrangement. Both commands use hi-hat, snare and kick, preserve the respective original string parts and pedal markings, and load the same frozen checkpoint. The first plays two bowed violins. The second has all four string players pluck in one world.

```bash
band=examples/demos/holiday_band
run=(uv run --extra video --with 'mido==1.3.3' python)
"${run[@]}" "$band/perform_score.py" "$band/scores/jingle-bells-bowed-backbeat.mid" --compact-audio
"${run[@]}" "$band/perform_score.py" "$band/scores/jingle-bells-backbeat-pizzicato.mid" --strings pizzicato --compact-audio
```

### Recorded ensemble evaluations

Each recording below used the same frozen checkpoint. A plucked or struck note must excite the intended instrument voice within 120 ms of the written onset at the microphones. A bowed note must also have a measured median pitch within 50 cents. The shared-entrance column counts beats on which every written attack qualified and the first and last arrivals were within 50 ms.

| Arrangement and lossless recording | Notes matched / written | Extra attacks | Shared entrances within 50 ms / written | Median spread on complete entrances |
| --- | ---: | ---: | ---: | ---: |
| [When the Saints Go Marching In, pizzicato](media/soft-dynamics-saints-backbeat.flac) | 56 / 56 | 9 | 20 / 20 | 15.6 ms |
| [Lightly Row, pizzicato](media/soft-dynamics-lightly-row-backbeat.flac) | 61 / 61 | 10 | 21 / 21 | 19.6 ms |
| [Frère Jacques, bowed violins and piano pedals](media/soft-dynamics-frere-jacques-pedals.flac) | 60 / 61 | 0† | 11 / 15 | 26.3 ms |
| [Jingle Bells, pizzicato backbeat](media/soft-dynamics-jingle-bells-backbeat-pizzicato.flac) | 192 / 197 | 16 | 39 / 47 | 19.0 ms |
| [Jingle Bells, bowed backbeat](media/soft-dynamics-jingle-bells-bowed-backbeat.flac) | 226 / 231 | 5† | 24 / 47 | 35.5 ms |

† Unwritten bowed attacks are ungraded. The figure counts extras on piano, drums and plucked strings. The release and timing baselines, all six individual grades, physical pedal travel, grasp measurements, and score, weight and audio fingerprints are available in the [evaluation report](media/demonstration-free-evaluation.json). Each FLAC uses one playback gain for the entire stereo recording.

In the bowed *Jingle Bells* take, the drummer sounded all 79 kit notes and both stick hands and both bow hands maintained contact. The snare's strong group was 10.5 dB louder than its soft group. The hi-hat difference was 0.17 dB and the kick difference was −1.08 dB. The targets for note timing and note loudness are graded independently.

The original full-kit *Jingle Bells* requires the drummer to move between hi-hat, rack tom, snare, floor tom and ride. The first independent checkpoint stopped at 25.59 s of 36.49 s. With the revised wrist controller, the drummer lost both sticks and Newton stopped at 19.38 s. The backbeat arrangements keep the note times and replace the traveling tom and ride attacks with hi-hat and snare. The four-bar *Frère Jacques* retains traveling right-stick parts.

The first independently trained actors matched 52 of 71 notes in the bowed *Ode to Joy*. The first velocity-dependent players matched all notes in both *Saints* and *Lightly Row*, with 8 of 20 and 9 of 21 shared entrances within 50 ms. The next ensemble brought those counts to 20 of 20 and 21 of 21, with 25 and 26 extra attacks. [First Ode recording](media/demonstration-free-ode.flac) · [Earlier Saints recording](media/qualified-saints-backbeat.flac) · [Earlier Lightly Row recording](media/qualified-lightly-row-backbeat.flac)

To train fresh policies, use the following sequence in the Newton CUDA environment. The `--parent` and `--proposal` options can also continue a previous demonstration-free search. Use a new output directory for a new experiment.

```bash
for side in stick-left stick-right; do
    "${run[@]}" "$band/grip_policy.py" "$side" --from-limits --stage-contacts --worlds 12 --generations 28 --output logs/free-grips
done
"${run[@]}" "$band/grip_policy.py" bow --from-limits --seated --worlds 48 --generations 52 --seed 971 --output logs/free-grips
"${run[@]}" "$band/train_free_players.py" --grips logs/free-grips --output logs/free-strikes
for desk in violin_1 violin_2; do
    "${run[@]}" "$band/train_free_bows.py" "$desk" --grip logs/free-grips/bow.json --output "logs/free-$desk"
    "${run[@]}" "$band/qualify_free_bows.py" "$desk" --actor "logs/free-$desk/$desk-bow.npz" --grips logs/free-grips/bow.json --output "logs/qualify-$desk"
    cp "logs/qualify-$desk/$desk-bow.npz" logs/free-strikes/weights/
done
"${run[@]}" "$band/perform_score.py" "$band/scores/ode.mid" --policies logs/free-strikes/weights
```

The later search fits velocity-conditioned actions from the players’ own episodes with `refine_free_players.py`. The shared audition and both second-violin qualification phrases are included under `policies/demonstration-free-qualified/exercises`. `qualify_free_players.py` checks the score and actor fingerprints in the recorded auditions before selecting the six desks. The bow qualifier can try multiple stopping-force gains on both MIDI exercises in one run using `--fractions .96 --stop-gains 1 --normal-gains 0 6 14 --scores bow-phrases.mid bow-long-shifts.mid`.

A further pizzicato search used the actual neighboring string struck during each exercise to adjust lateral aim, finger depth and sweep. The release threshold is a learned contact impulse. The controller integrates the force on the intended string and retracts the fingertip when it reaches that threshold. Violin I retained a wrist-angle adjustment because adding an impulse threshold missed two audition notes. Violin II and viola selected force-triggered release. The selected settings, candidates and validation counts are saved in [the release training record](policies/demonstration-free-release/training.json). `fit_free_plucks.py` reproduces the eight frozen files from the preceding ensemble and the two fingerprinted Newton auditions.

The final drummer auditioned three strike depths at each of four velocities in randomized order. A depth correction that tapers out at medium velocity raised its synthetic hi-hat result from one of four to four of four. Run `train_free_dynamics.py --parent policies/demonstration-free-release --output logs/quiet-drummer` from this demo directory to repeat the search. The final checkpoint differs from the preceding ensemble only in the drummer's left-hand velocity response.

## Earlier demonstration-trained policies

[Watch the full policy-driven Jingle Bells film](media/jingle-bells-policy.mp4) · [Hear the lossless recording](media/policy-jingle-bells.flac) · [Inspect the note-by-note criteria and instrument results](media/policy-concert-evaluation.json)

The previous recital is preserved at [checkpoint/holiday-ensemble-phrasing-v1](https://github.com/kellyguo11/IsaacLab-public/tree/checkpoint/holiday-ensemble-phrasing-v1). The learned playback path accepts multitrack MIDI, MusicXML and compressed MXL. Each of the six players has its own frozen parameters. All players follow one conductor clock. A score can change their actions, but it cannot directly trigger a sound. Audio comes from Newton contact, key and tread travel, string motion, bridge force and the stage microphones.

Play a new score with one command below. Each run creates its own take directory with the input score, physics recordings, stereo WAV and an independent assessment. Add `--film` to render the actual robot performance with Blender 4.5 LTS. For a six-player all-pizzicato score add `--strings pizzicato`. To reproduce the earlier demonstration-trained recordings, explicitly select `--policies examples/demos/holiday_band/policies/concert` for bowed violins or `--policies examples/demos/holiday_band/policies/acoustic-timing` for pizzicato.

```bash
uv run --extra video --with 'mido==1.3.3' python examples/demos/holiday_band/perform_score.py examples/demos/holiday_band/scores/jingle-bells.mid --policies examples/demos/holiday_band/policies/concert
```

Run from the repository root in the Newton CUDA environment. The video extra supplies the recording dependencies. Mido decodes Standard MIDI Files. Scores can change tempo between bars. Note-offs, velocity, simultaneous parts on separate effectors and the sustain and sostenuto controllers are supported.

```bash
band=examples/demos/holiday_band
score="$band/scores/ode.mid"
run=(uv run --extra video --with 'mido==1.3.3' python)
"${run[@]}" "$band/play.py" --viz none --midi "$score" --policies "$band/policies" --bowed-desks --capture-stage --output logs/policy-ode
for desk in violin_1 violin_2; do
    "${run[@]}" "$band/concert_bows.py" "$desk" --midi "$score" --policies "$band/policies" --output logs/policy-bows
done
"${run[@]}" "$band/policy_review.py" logs/policy-ode "$score" --bows logs/policy-bows --output logs/policy-ode-review.json
"${run[@]}" "$band/bowed_film.py" logs/policy-ode logs/policy-bows logs/policy-stage
"${run[@]}" "$band/photograph.py" logs/policy-stage --fps 24 --width 960 --samples 12
```

The same entry point accepts MusicXML and compressed MXL parts named Piano, Violin I, Violin II, Viola, Cello and Drum Kit. The notation reader expands written repeats and ties, applies tempo and dynamics, and keeps each violin on its own staff. Kit noteheads use their MusicXML `midi-unpitched` sound assignments. Pedal parts currently require MIDI CC64/CC66. The take stores the original notation, its normalized MIDI and hashes for both. This command performs a two-bar *Au clair de la lune* arrangement with all six robots.

```bash
uv run --extra video --with 'mido==1.3.3' --with 'music21==9.7.1' python "$band/perform_score.py" "$band/scores/au-clair-de-la-lune.musicxml" --strings pizzicato --policies "$band/policies/acoustic-timing"
```

The recording commands above reproduce the first *Ode* film. For the sixteen-bar bowed Christmas refrain, use the one-command runner above, or set `score="$band/scores/jingle-bells.mid"` and supply `--policies "$band/policies/concert"` to all three physical takes. For audio without a stage capture, pass `--audio-only` to `bowed_film.py`.

The full [single-world Jingle Bells film](media/jingle-bells-pizzicato-policy.mp4) and [lossless recording](media/policy-jingle-bells-pizzicato.flac) use `scores/jingle-bells-pizzicato.mid`, `--strings pizzicato` and `--policies "$band/policies/acoustic-timing"`. The same Newton solve advances all six robots and all four plucked instruments, the kit and the piano. It matched all 197 written notes and recorded 25 extra attacks (12 from Violin I, 2 from Violin II and 11 from the cello). The median spread on shared beats was 13.3 ms. The 90th percentile was 33.0 ms. Both stick hands maintained contact. [Per-note single-world measurements](media/policy-single-world-evaluation.json).

For six policies playing in a single Newton world, run the all-pizzicato arrangement. The bowed arrangement records the two violinists in their own Newton worlds and places their measured motions and sound on the same stage clock. These players cannot hear each other or recover a shared beat if another player slips. The renderer uses the recorded link poses.

```bash
"${run[@]}" "$band/play.py" --viz none --midi "$band/scores/hot-cross-buns-pizzicato.mid" --policies "$band/policies" --output logs/policy-pizz
"${run[@]}" "$band/policy_review.py" logs/policy-pizz "$band/scores/hot-cross-buns-pizzicato.mid" --output logs/policy-pizz-review.json
```

| Player | Written part and learned action |
| --- | --- |
| Piano | Channel 1. The right index reaches C4, D4, E4, F4 and G4. Two fitted ankle controllers accept CC66 and CC64. |
| Drum kit | Channel 10. The left stick plays hi-hat and rack tom. The right plays snare, floor tom and ride. The foot operates the kick. Each hand has twenty finger joints and an independent free stick. |
| Violin I and II | Channels 2 and 3. Each has a pizzicato actor and a separate bowed actor for D4, E4, F4 and G4 on the D string. The left fingertip changes the stopped length. The right arm moves a free bow. |
| Viola and cello | Channels 4 and 5. The right hand plucks the learned open strings, C3/G3 and C2/G2 respectively. |

The MIDI reader and the conductor clock are conventional software. The strike policies learn a mapping from neighboring note identities, velocities, relative times and the preceding tactile load to joint targets at 200 Hz. The bow networks learn finger placement, bow speed and pressure. A calibrated inverse-kinematics map converts those targets to motor commands. A 600 Hz contact servo uses force feedback. The piano, kit and plucks run at 1,200 Hz. The concert score controllers are available to collect demonstrations. Learned playback bypasses their note-specific joint paths, stick aiming and per-piece rehearsal offsets.

The instruments and G1 pelvises start in registered positions. Tools start aligned inside the hands and are free under gravity. A tabletop pickup, unfixtured balance, two-handed piano chords, arbitrary keys, changing strings with a bow, scanned notation and hardware transfer are outstanding capabilities. The strike benchmark grades attack timing and voice. Piano key release duration and independent dynamics accuracy still need benchmarks.

### Performances on other scores

These four-bar arrangements were excluded from parameter fitting. *Ode*, *Mary* and *Hot Cross Buns* were also used during development to diagnose failures. *Frère Jacques* was introduced after fitting the strike actors and has different string and percussion parts. Its conductor moves from 100 to 110 BPM in bar three. The same frozen weights perform every take in this table.

| Arrangement | Notes matched / written | Measured extra attacks | Median spread on shared beats |
| --- | ---: | ---: | ---: |
| [Ode to Joy, concert film](media/ode-to-joy-policy.mp4), two bowed violins | 66 / 71 | 14 | 100 ms |
| [Mary Had a Little Lamb](media/policy-mary-had-a-little-lamb.flac), two bowed violins | 63 / 69 | 13 | 83 ms |
| [Frère Jacques](media/policy-frere-jacques.flac), two bowed violins and piano pedals | 57 / 61 | 8 | 56 ms |
| [Hot Cross Buns](media/policy-hot-cross-buns.flac), four plucked strings in one world | 67 / 73 | 21 | 21 ms |

Both drumsticks maintained contact through these performances. The greatest distance between a bow frog and its palm registration was 9.1 mm. On *Ode*, the pianist struck all 15 notes, the drummer struck all 24 written notes and added five strikes, and the cello plucked seven of eight and added nine. In *Frère Jacques* both ankle controllers depressed their treads through approximately 95% of the written pedal windows. Both treads were up throughout the unmarked time. The FLAC recordings retain the relative instrument dynamics. *Frère Jacques* uses one fixed 0.854 recorder gain to fit in the playback range. Per-instrument results, pedal measurements and exact policy and score hashes are in the [evaluation](media/policy-evaluation.json).

### Calibrating the time from motor action to sound

Pass `--policies examples/demos/holiday_band/policies/acoustic-timing` to use the second set of weights. The trainer learns one timing residual per physical voice from the same training takes and penalizes unintended contact with other keys and strings. It applies the learned correction to motor preparation. The conductor, microphone sample clock and scored note times stay fixed. Add `--acoustic-feedback` to the strike training command to fit this version. Both sets use the same bowed actors.

On the separate two-bar `strike-validation.mid` exercise, all six players reduced median onset error. The drum figure fell from 20.5 ms to 4.5 ms and the cello from 42.8 ms to 13.8 ms. On the four-bar *Frère Jacques* pedal score, the spread between players on shared beats fell from 56.0 ms to 34.9 ms. The drummer's median error went from 19.5 to 5.7 ms and the cello's from 66.1 to 20.3 ms. The number of matched notes and extra attacks was unchanged on that piece. On *Ode*, the cello dropped three extra plucks and still missed one of eight written notes. The [comparison](media/policy-timing-comparison.json) includes the outcome for each instrument.

Across the four excerpts, the shared-beat spread fell from 100 to 79 ms for *Ode*, 83 to 64 ms for *Mary*, 56 to 35 ms for *Frère Jacques* and 21 to 16 ms for *Hot Cross Buns*. Correct note counts stayed the same. *Hot Cross Buns* gained two unintended attacks. On the randomized exercise the shared-beat spread increased from 16.7 to 19.9 ms even as individual timing errors decreased.

### Full-length bow policies

Pass `--policies examples/demos/holiday_band/policies/concert` for the full-length bow performers. These combine the first six strike/pluck actors with two new bow actors. The right hand learns how far to draw and where to reverse, keeping the previous stroke's endpoint as state. Training fits it to score-conditioned teaching strokes and searches finger closure in actual Newton episodes. At performance time it derives new wrist targets from the supplied notes. Pressure comes from a learned score-dependent model and measured hair/string load. Violin II additionally steers its left finger from tactile contact position. The three learned stopping lengths for E4, F4 and G4 were 35.9, 52.3 and 82.4 mm from the nut.

The first long rollout lost the bows after approximately 12 and 31 seconds. On the final 16-bar *Jingle Bells* run, each of the 66 bowed notes had a median measured pitch within 50 cents of its written pitch. Both hands maintained contact for all 21,892 physics steps per violin. Maximum bow-to-hand displacement was 11.5 mm for Violin I and 11.4 mm for Violin II. At the audience microphones, 31 of 33 and 33 of 33 respectively met both pitch and timing tolerances. Across the first eight bars, the median absolute attack errors at the audience position were 28 ms and 34 ms. The two late Violin I attacks were the D at 16.87 s and the E at 24.37 s. In a separate cold-start test, the piano and first violin shared a single entrance. The violin sounded D4 at 293.5 Hz and reached half level 143 ms late. The training used the Christmas refrain. The score reader, alternating bow direction, inverse kinematics and force servo are supplied components. The earlier demonstration controller is used to generate teaching data.

The [complete learned Jingle Bells recording](media/policy-jingle-bells.flac) matched 229 of 231 written attacks. The 38.49-second stereo file uses the concert’s fixed violin balance and a single recorder gain of 0.747 throughout. The piano played all 51, the kit all 79, the viola all 16 and the cello all 19. The cello also excited its neighboring G string 12 times. Both sticks maintained contact throughout. The median spread on shared beats was 49.8 ms, with a 90th percentile of 96.7 ms. The checks use a 120 ms attack window and a 50-cent bow pitch window. Extra bow sounds are ungraded. The [per-instrument measurements](media/policy-concert-evaluation.json) also cover *Ode* (67/71), *Mary* (63/69), and *Frère Jacques* (57/61) with these exact weights. The [training audit](media/policy-bow-learning.json) includes retained and dropped bows, pitch results and actor hashes.

On repeated E4s, the pianist’s median peak touch went from 4.6 N in soft notes to 8.3 N in strong notes. The median recorded level rose 3.5 dB. The strong hi-hat strokes were 0.8 dB quieter than the soft ones. Accent control still varies by instrument. Nine further cellist policies changed the learned C2 pluck path or wrist angle. On a six-note C2/G2 exercise the baseline matched five notes and added two attacks. None improved that result under the selection criteria, so the original cello weights remain in the concert. [Cello trials and selection criteria](media/policy-cello-clearance.json).

In a separate prospective test, all six players read two new bars of [Au clair de la lune](scores/au-clair-de-la-lune.musicxml) from MusicXML and performed them in one Newton world using the acoustic-timing policies. The tempo changes from 96 to 108 BPM and the written dynamic from mezzo-piano to forte. The recording contains all 30 written notes and six unintended attacks. The median shared-beat spread was 30.5 ms. [Listen to the performance](media/policy-au-clair-de-la-lune.flac) · [Single-world results](media/policy-single-world-evaluation.json).

To reproduce this training, use the recorded bow recital and practice takes from the next section. The optional training dependency is scikit-learn. The additional 36-generation grasp search supplied a finger configuration that failed every fully open handover on its own. A 13% blend with the demonstrated finger pose retained both free tools during the concert. The complete [grasp search](policies/grasps/bow-long-search.json) distinguishes that result from the partially open handover benchmark.

```bash
uv run --extra video --with mido --with 'scikit-learn==1.9.0' python "$band/bow_phrase_policy.py" "$band/policies" logs/bow-recital logs/bow-practice --output logs/phrase-initial
"${run[@]}" "$band/train_bow_retention.py" logs/phrase-initial logs/bow-recital "$band/scores/jingle-bells.mid" logs/phrase-search logs/phrase-selected --phrase-grip "$band/policies/grasps/bow-long-search.json" --finger-takes logs/bow-recital logs/bow-practice
```

### Training and evaluation

The strike actors are fitted with offline advantage-weighted regression over recorded Newton actions. A value baseline estimates return from score and tactile features. A correct instrument attack earns more return when it arrives nearer the written onset. Extra attacks and lost drumstick contact reduce return. The compact archive contains the physical training observations, demonstrated actions, previous-policy actions and contact-derived attacks needed to refit the released strike actors.

```bash
unzip -q "$band/media/policy-training-takes.zip" -d logs/policy-training
"${run[@]}" "$band/ensemble_policy.py" logs/policy-training/{recital,practice,practice-policy} --grips "$band/policies/grasps" --output logs/trained
for desk in violin_1 violin_2; do
    "${run[@]}" "$band/concert_bows.py" "$desk" --output logs/bow-recital
    "${run[@]}" "$band/concert_bows.py" "$desk" --midi "$band/scores/practice-bowed.mid" --output logs/bow-practice
done
"${run[@]}" "$band/bow_servo.py" logs/bow-recital logs/bow-practice --output logs/bow-initial
"${run[@]}" "$band/train_bow_contact.py" logs/bow-initial "$band/scores/practice-bowed.mid" logs/bow-search logs/bow-contact
"${run[@]}" "$band/refine_bows.py" logs/bow-contact logs/bow-search "$band/scores/bow-validation.mid" logs/bow-validation logs/trained
```

Bow training starts with 48 randomized teaching phrases per violinist plus the two physical demonstration scores. It then varies stopping position, depth and bow pressure in Newton and selects actions by measured pitch, attack timing and grasp retention. The grasp bench independently searches the twenty Wuji finger targets under randomized handovers and compares retention with an open-finger control. For example, run `grip_policy.py bow --worlds 16 --generations 15 --opening .35 --output logs/grasps`. The same entry point accepts `stick-left` and `stick-right`. A stationary handover and a moving musical performance are evaluated separately.

A second bow pass fits audible timing and finger-placement residuals using the practice rollouts. A fresh randomized score selects the more successful candidate for each player. Violin I retained the preceding actor. Violin II selected the correction, raising its independent exercise reward from 0.361 to 0.481. Its four-bar *Ode* take had eight pitches within 50 cents, with six attacks inside the 120 ms timing window. The preceding actor had eight inside both windows on that piece. The release retains the choice made on the independent exercise.

The grader matches distinct physical attacks of the requested key, drum or string to notes within 120 ms at the microphone. Bowed notes must also sound within 50 cents of the written pitch. A missing bow attack counts as a miss. Extra bowed notes have no independent detector. Ensemble spread is the difference between the earliest and latest measured entrances on a shared written beat, with one vote per instrument. These tolerances allow audible mistakes.

## Playing with the ensemble

[Compare the first eight bars with the full band](media/opening-ensemble-comparison.flac) · [Inspect the microphone timing of each entrance](media/ensemble-timing.json)

The opening comparison plays the previous eight bars first. After one second of silence, the new performance begins at 18.94 s. The same playback gain applies to both excerpts. The piano, drum kit, viola and cello use the same recorded samples in both mixes.

The first two bars of each refrain now give the violins the piano’s three repeated attacks, including a lighter middle stroke. Both left fingers stay seated through the repeated notes while the bows change direction. In the remainder of the piece both violinists support actual piano entrances on beats one and three. They leave space when the pianist holds a note. The opening eight bars have 17 shared bow attacks and the second half has 16. A fixed 9 dB trim for both violin tracks places their combined opening RMS level 2.5 dB below the piano. In the previous mix the pair was 5.5 dB above it.

| Audience measurement | Previous bars 1–8 | Revised bars 1–8 | Previous bars 9–16 | Revised bars 9–16 |
| --- | ---: | ---: | ---: | ---: |
| Median absolute violin-to-piano gap | 20 ms | 8 ms | 22 ms | 10 ms |
| Median absolute violin-to-ensemble gap | 26 ms | 14 ms | 26 ms | 11 ms |
| 90th percentile violin-to-ensemble gap | 93 ms | 29 ms | 124 ms | 28 ms |
| Median gap between the two bows on shared entrances | 25 ms | 10 ms | 15 ms | 15 ms |

The violin attack time is the first sustained crossing of half its individual stroke level. For the other players, the review measures the strongest spectral rise in the actual microphone stem near each physical strike or pluck. The ensemble reference takes the median across participating players, with one vote for the kit even on a simultaneous cymbal and kick. Each comparison uses the same written beat. The largest first-half difference from the piano is violin II arriving 67 ms early in bar three. Its largest second-half difference is 127 ms late in bar twelve. Both free bows maintained hand contact on all 21,891 physics steps. All 66 notes have a median sounding pitch within four cents of the score.

At 112 BPM the first violin uses motor timing adjustments from a Newton rehearsal. They shift the right arm’s physical start and release commands by −69 to +51 ms. The written cue times and microphone sample clocks stay fixed. The second violin uses the nominal controller. Use `--nominal-timing` when recording an unrehearsed take. Fresh GPU runs can speak differently on the same commands. One repeat produced an octave overtone on violin II’s second stroke. To replay the exact violin takes used in the film, extract the [recorded bridge forces, contact loads, string motion and player poses](media/bowed-performance.zip) to `logs/bows` and start at the assembly command below. To reproduce the comparison, use the recording and assembly commands below for the current version and the previous checkpoint at `2bb314cf4a`. Then run the audit against the same accompaniment.

```bash
uv run --extra video python examples/demos/holiday_band/ensemble_review.py logs/kit logs/previous-bows logs/previous-stage logs/bows logs/bowed-stage ensemble-timing.json --opening-comparison opening-ensemble-comparison.flac
```

## Previous checkpoint for bowed violin attacks and pitch

[Watch the complete revised recital](media/jingle-bells-bow-acoustics.mp4) · [Hear the complete isolated violin duet](media/violin-duet.flac) · [Compare the entrances against the score](media/violin-entrances.mp4) · [Inspect all 32 entries in both takes](media/bowed-note-audit.json)

The entrance comparison plays the same 4.5 seconds twice, with the revised take starting at 5.25 s. Both excerpts use one gain for the pair to match their overall levels. The bars show the written notes. The traces below them show measured microphone levels. The piano has the melody. The violinists have sixteen harmony entrances each and share eight attack times.

| Recorded measurement | Previous violin I | Revised violin I | Previous violin II | Revised violin II |
| --- | ---: | ---: | ---: | ---: |
| Median absolute attack error | 189 ms | 11 ms | 297 ms | 17 ms |
| Frames within half a semitone of the written pitch | 401/626 | 625/626 | 363/584 | 578/584 |
| Absolute median pitch error of the worst individual note | 1,200 cents | 3.6 cents | 1,198 cents | 2.5 cents |

The audit uses the isolated audience recordings. It detects an attack when three successive 5 ms RMS bins exceed 15% of the stroke level. A second measurement uses 50% to distinguish a quiet scrape from the main attack. Pitch is estimated independently of the score over 80–1,100 Hz using 60 ms windows every 20 ms. Quiet and unvoiced windows count against pitch coverage. At the shared entry at 4.014 s, the original E4 and G4 crossed the 15% threshold 493 and 453 ms late. The revised E4 crossed 12 ms early and the G4 crossed 3 ms late. At 8.30 s the second violin still has a precursor 113 ms early. It reaches half level 3 ms late.

- **Fingering.** The score positions the left index on the 328 mm D string. When the load and tactile indentation seat the fingertip, the indentation-weighted sensor position sets the reflecting end of the string. Lifting the finger restores the nut. In a separate Newton bowing study, advancing the finger command 6 mm moved the measured stop from 35.6 to 42.5 mm and raised the sustained note from 329.3 to 337.0 Hz. The open D before the stop measured 293.4 Hz in both runs.
- **Bowing.** The free bow and hand run in Newton at 600 Hz. The controller maintains light pressure through rests and starts accelerating the arm before the cue. A finite hair line crossing the wire from above generates normal load from a 480 N/m contact spring. A 48 kHz transverse waveguide computes the traction needed to carry the string at the measured bow speed. Its sticking limit is 0.28 times the normal load, followed by a velocity-weakening slip curve. The mean tangential reaction and the normal reaction act back on the bow at the contact point. This coefficient is a model parameter. Individual hairs, rosin heating, torsion and sympathetic vibration of adjacent strings are outside the model. The neighbouring strings cleared the hair during the written strokes. During releases, the geometric overlap reached 0.25 mm on violin II. The model only sounds the D string. [Bow–string scattering](https://www.dsprelated.com/freebooks/pasp/Bow_String_Scattering_Junction.html)
- **Radiation and tone.** Measured bridge force drives fixed resonances for body and air radiation. Direct, floor and rear-wall paths carry the result to the two audience microphones. An 800 Hz body resonance and a broader high-frequency path bring upper partials back into the sound. The median spectral centroid of sustained E4s rose from 405 to 711 Hz, compared with 813 Hz for a recorded forte E4. The corresponding G4 rose from 488 to 899 Hz, while the reference measured 1,684 Hz. The upper violin still sounds darker by this measure. The transfer function is shared across notes and desks. The recorded violins are calibration and listening references only. [Reference performances](https://github.com/sgossner/VSCO-2-CE/tree/440300901dfe9275fd84e0b7763af1f8443ae62e/Strings/Solo%20Violin/Arco%20Vib)

The preceding bowed recital is preserved at `2bb314cf4a`. With its original assembled stages available, run `uv run --extra video python examples/demos/holiday_band/bowed_compare.py logs/previous-stage logs/bowed-stage violin-entrances.mp4` to recreate the level-matched comparison.

## Recital staging and review

- At 1.33 s the side view shows the Wuji index depressing E4. At 4.3 s the rear view shows both ends of the keyboard and the bench. The bench and pelvis share the A0–C8 midpoint. Moving the keyboard 282 mm required a new wrist approach and a fresh Newton accompaniment take. The pianist plays the melody with the right index. [Yamaha’s bench-position guide](https://au.yamaha.com/en/musical-instruments/pianos/explore/musical-instrument-guide/piano/play/play002.html)
- At 9.35 s the stick strikes the hi-hat. The profile shows the hi-hat’s two opposing bronze plates, lower felt seat and clutch. The upper plate tilts on the mount and flexes under the stick. The lower plate sits on an inclined seat with contact around its rim. The score uses a closed hi-hat and a separate single ride. The tom, snare and kick hoops have open centers. [Yamaha’s kit guide](https://hub.yamaha.com/drums/d-how-to/buying-your-first-drum-set/)
- At 24.8 s the overhead violin view shows the two f-holes on opposite sides of the fitted bridge. The 328 mm violin scale places the bridge 195 mm from the upper body edge. The apertures pass through 2.8 mm of arched spruce. The viola and cello use scaled plates. These carved shells are visual geometry. String contact, vibrating length and bridge-force audio use their existing physics models. [The Met’s front and side views of the Gould violin](https://www.metmuseum.org/art/collection/search/503045)
- Blender Cycles photographs recorded Newton poses with shutter blur. The two bowed violin performances use the same measured takes as the original film. The accompaniment was recorded again with the revised piano and kit. The head guards contain visual sensor housings modeled from the G1 product reference. [Unitree G1](https://www.unitree.com/g1/)


The final recording registered all 51 piano notes and 79 scored kit attacks. Front-edge key dips ranged from 10.20 to 10.44 mm, and the three grand casters carried load throughout the settled take. The mounted hi-hat rims stayed 0.27–9.63 mm apart across all 43,783 solver steps. Both sticks registered hand contact at every step. Twelve lighter, unscored G2 contacts from the cellist are audible in the recorded stem. The instrument-layout and key-travel measurements are in the review script’s `performance-review.json` output.

## Original bowed concert film

Both violins play all sixteen bars alongside grand piano, full kit, plucked viola and plucked cello. The two-violin camera starts at 1.55 s, the bow-hand close-up at 4.00 s and the drumstick close-up at 6.78 s. The 38.5-second film includes the acoustic decay.

This is a multitrack Newton recording. The piano, drummer, violist and cellist come from the full-kit concert take. Each violin was simulated continuously in its own Newton MJWarp run at 600 Hz on the same score clock. Blender places the measured robot, bow and string poses at their respective seats. Interaction forces between desks are outside this recording. Each violin is supported at the shoulder fixture. Pickup from a stand and hardware transfer remain untested.

- Each five-finger Wuji hand grips a free 60 g bow with two flanges bordering its winding. Both hands registered contact on all 21,891 steps. The largest frog displacement relative to the hand was 11.6 mm and 12.1 mm for violins I and II. Opening the first violinist’s hand at 35.0 s released the bow. Its measured hand load reached zero and the frog ended 1.74 m from the registered grip.
- The two right arms alternate draw direction. Their left index fingers lift for open D4 and shorten the vibrating string for E4, F4 or G4. The score supplies motor targets. The sensed stop, measured hair speed and contact load drive the 48 kHz string solver. The original review found peaks within 3.8 cents in five central windows per note, searching only 255–465 Hz. The wider microphone audit on this branch also detects late attacks and octave errors that this check missed. Hair contact occupied 61–100% of the evaluated central portion of individual strokes.
- The stereo microphones receive the bowed violins’ recorded bridge forces through the same radiation model for both violins and the same direct and reflected paths as the rest of the band. Each dry source uses the same fixed recorder gain. The film replaces the old violin stems and retains the original drumstick contacts, all 79 percussion attacks and the lower strings’ additional unscored plucks. The raw violin recordings include both tactile strips, bow contact loads and 49 measured string positions per frame.
- The first violin’s recorded E4 is darker than the solo-violin reference. Over a 380 ms sustained window the simulated microphone signal had a 513 Hz spectral centroid, compared with 789 Hz for the reference. The generated film uses the simulated instrument audio throughout. [VSCO reference recording](https://github.com/sgossner/VSCO-2-CE/tree/440300901dfe9275fd84e0b7763af1f8443ae62e/Strings/Solo%20Violin)

To reproduce the revised film, record the accompaniment and both violin parts, then assemble and photograph them. The assembly writes the pitch and contact measurements for each bowed note to `performance.json`.

```bash
uv run --extra video python examples/demos/holiday_band/play.py --viz none --capture-stage --drum-part fills --output logs/kit
uv run --extra video python examples/demos/holiday_band/review_performance.py logs/kit
uv run --extra video python examples/demos/holiday_band/concert_bows.py violin_1 --output logs/bows
uv run --extra video python examples/demos/holiday_band/concert_bows.py violin_2 --output logs/bows
uv run --extra video python examples/demos/holiday_band/bowed_film.py logs/kit logs/bows logs/bowed-stage
uv run --extra video python examples/demos/holiday_band/photograph.py logs/bowed-stage --engine cycles --width 1280 --fps 24 --samples 32
```

## Fingering and bowing study

[Watch the 7.2-second fingering and bowing study](media/violin-study.mp4).

The separate violin bench plays open D4, stopped E4 and open D4 on one physical D string. One take uses three fingertip plucks. The other changes pitch in a single down-bow. Both use the manufacturer's Unitree G1 and five-finger Wuji assets in Isaac Lab's Newton MJWarp backend. The public tag `checkpoint/holiday-ensemble-open-pizzicato-v1` preserves the six-player concert.

Run from the repository root in its Newton environment. The movie renderer on headless Linux uses EGL. The first run downloads the same pinned robot and hand descriptions as the concert.

```bash
MUJOCO_GL=egl uv run --extra video --with 'PyOpenGL==3.1.10' python examples/demos/holiday_band/violin_study.py --output logs/violin-study --movie
uv run --extra video python examples/demos/holiday_band/violin_study.py --output logs/violin-control --offset-mm 5
uv run --extra video python examples/demos/holiday_band/violin_review.py logs/violin-study --shifted logs/violin-control
```

Open `violin-study.mp4` for both articulations. Each clip shows the robot and a synchronized close-up at normal speed. The WAV files preserve their relative dynamics. The two `*-E4-reference-then-sim.wav` files play a level-matched real E4 first and the simulated E4 second. The review downloads pinned Versilian Community Edition recordings for comparison. [Reference performances](https://github.com/sgossner/VSCO-2-CE/tree/440300901dfe9275fd84e0b7763af1f8443ae62e/Strings/Solo%20Violin)

- The arco bow is a 60 g free body. The Wuji motors close the five fingers around the leather winding and ebony frog. Newton resolves their contact and friction. The arm uses the measured hair pressure to adjust its height at 600 Hz. The string reaction acts on the bow at the hair. The shoulder fixture supports the violin. The study starts with the bow placed between the fingers.
- Opening the hand at 3.0 s leaves the bow in free fall. In the release take the fingers lost all contact and the frog ended 0.82 m from the hand. With the same score and a closed hand, final displacement at the frog was 8.4 mm. The normal take had a median 3.0 N total hand-to-bow contact load during the draw. Run `violin_study.py --technique arco --release-at 3 --output logs/violin-release --movie` to repeat the release control. [Watch the release](media/bow-release.mp4).
- Two strips of Newton hydroelastic taxels read the solver-driven Wuji fingertip and hair geometry in instrument coordinates. After a loaded finger seats against the board, the measured pressure-weighted contact position shortens the vibrating length. Lifting the finger restores the nut as the endpoint. The score supplies hand targets. The string solver receives the measured contact state.
- Two transverse travelling waves meet at the measured excitation position. The 48 kHz model reflects the waves at the bridge and active finger or nut. Fingertip friction or velocity-dependent rosin friction transfers energy according to measured speed and contact load. The block-averaged tangential force feeds back to the robot. Both techniques drive the same reduced violin-body filter. [Bowed-string scattering model](https://ccrma.stanford.edu/~jos/pasp/Bowed_Strings.html)
- The recording contains Newton joint poses, string displacement in metres, both tactile arrays, contact loads and bridge force. The camera shows the measured pose and string amplitude. The review measures pitch from the audio, the decay or sustain of the middle note, spectral balance, clearance over adjacent strings and response to deliberately displaced fingering.
- The bench models the transverse vibration of the D string. The three neighboring strings establish the crowned bridge and bow-clearance geometry. This first-position, single-stroke study is independent of the full quartet score.

The isolated plucks measured 293.81, 329.37 and 293.82 Hz. The freely held bow produced 293.55, 329.32 and 293.59 Hz. During the central 2.46 s of the draw, the hair loaded the D string throughout. Minimum clearance to its neighbors was 0.27 mm and the excitation taxels registered on 99.1% of the steps.

The plucked E4 fell 17.0 dB during the measurement interval and the bowed E4 fell 0.9 dB. The same measurements on the reference recordings gave a 20.5 dB decay and an 8.1 dB rise, respectively. The simulated E4 spectral centroids were 350 Hz plucked and 1,501 Hz bowed. The comparison recordings measured 353 Hz and 819 Hz. The sustained bow in this take sounds brighter than the reference. The shoulder fixture still supports the instrument.

## Drumstick grasp

Each 37 cm stick has six free degrees of freedom. Newton integrates the tapered maple shaft, rubber grip collars, wooden core and tactile felt head as one rigid body. Each hand starts with the handle placed across its palm. Its 20 finger motors curl against the handle under their torque limits. The grip is 21 mm in diameter. The simulated finger servos use six times the asset’s nominal stiffness and retain its torque saturation. Both hands can drop their sticks. The kick beater stays on the foot pedal linkage.

At 200 Hz the drummer uses the measured position of each striking head relative to its wrist to correct the arm trajectory. The controller sends motor targets to the robot. The head and playing surface transmit the strike through Newton contact. For tom and ride transfers, the planner follows nearby arm configurations through a sequence of Cartesian points. This limits shoulder and wrist reversals while the stick is free in the fingers. The recording includes both stick and wrist poses at 30 Hz, the load between each stick and its own hand at 1,200 Hz, finger encoders and the 25 head taxels. The positions used for stick tracking come from the simulator. A hardware implementation would need a calibrated tool tracker.

The default `--drum-part fills` includes tom and ride changes. Choose `--drum-part backbeat` to keep the hands over the hi-hat and snare. Both parts retain the same written onsets and accents and use the same physical stick models. The full-kit arms rotate the mallets across the head sensors’ field of view. Their stroke controller limits the pressure estimate to the measured felt reaction and adds the independently measured core load. The take records the raw pressure estimate, both contact loads and the command feedback separately.

To compare a held take with a deliberate release, run the same arrangement twice. The release command opens the fingers over 200 ms and retracts the wrists laterally to clear the falling handles. The review reports wrist-relative handle travel, hand contact forces and the number of scored strikes that actually sounded.

```bash
uv run --extra video python examples/demos/holiday_band/play.py --viz none --capture-stage --seconds 3.25 --output logs/sticks-held
uv run --extra video python examples/demos/holiday_band/play.py --viz none --capture-stage --seconds 1.45 --release-sticks-at 0.32 --output logs/sticks-release
uv run python examples/demos/holiday_band/review_sticks.py logs/sticks-held
uv run python examples/demos/holiday_band/review_sticks.py logs/sticks-release
uv run --extra video python examples/demos/holiday_band/photograph.py logs/sticks-held --drum-grips
```

The [playing close-up](media/drumstick-grasp.mp4) and [release close-up](media/drumstick-release.mp4) show the simulated grip load of each hand. In the 3.25 s full-stage take at `b1560b5c4e`, both hands remained in contact with their sticks throughout. The left stick sounded all three scheduled hi-hat strikes and the right sounded both scheduled snare strikes. Median hand loads were 14.2 N and 16.6 N. The grip centers moved up to 12.3 mm and 7.5 mm relative to the wrists. In the updated release clip, the fingers start to open at 0.32 s. Both hand loads end at zero. At the final recorded camera frame the grip centers are 131 mm and 252 mm from their original positions in the left and right hands. The left stick rebounds after contacting the kit.

In the [full-kit concert](media/jingle-bells-full-kit.mp4), Newton measured contact between each hand and its stick on all 43,783 physics steps. The left and right grips shifted at most 16.5 and 17.6 mm relative to their wrists. Median contact loads were 14.2 and 16.6 N. The recording matched all 79 written percussion attacks across the snare (26), hi-hat (22), ride (9), rack tom (4), floor tom (2) and kick (16). No additional percussion attacks sounded. All 51 piano and 67 quartet attacks matched the score. The quartet produced 25 additional attacks, including 11 on the cello.

The [six-player backbeat concert](media/jingle-bells-backbeat.mp4) includes the sound from the same Newton recording. The take ran for 36.486 s. Both hands had measured stick contact at every 1,200 Hz step. Maximum wrist-relative grip travel was 11.9 mm on the left and 16.1 mm on the right. All 26 hi-hat, 37 snare and 16 kick attacks matched the score, as did all 51 piano and 67 quartet attacks. The detector also counted 26 unscored string attacks. Recheck a take with `review_sticks.py` and the individual attacks in its `performance.json`.

In the full-kit take, the closed hi-hat and ride had spectral centroids of 8.08 and 1.72 kHz. The snare, rack tom, floor tom and kick measured 391, 129, 116 and 72 Hz. Held-out recordings of the same strokes measured 13.43 and 1.99 kHz for the cymbals and 669, 143, 188 and 66 Hz for the four drums. The simulated hi-hat and snare sound darker than their references. Run `sound_check.py` on the take to hear the 11 instrument comparisons.

## Concert film

The opening shot shows the whole sextet, then cuts to the front edge of the keyboard during the first phrase. A second full-stage angle shows the players together again during the repeat. Stills and movie frames evaluate the same body animations. The renderer checks the evaluated transforms against the Newton recording before photographing each take.

The low side view at 9.25 s shows the three piano legs meeting the stage. The cabinet has a nominal mass of 300 kg and rests on three braked twin-wheel casters. Newton records the vertical floor reaction at each caster in `grand_caster_normal_N`. The keyboard action, string bearings and pedal hinges use independent stage mounts. The finish on the stage boards meets the contact plane at the same height.

From the seated drummer’s perspective, the closed hi-hat is on the left, the snare is between the knees, the rack tom is mounted over the bass drum, and the floor tom and ride are on the right. The floor tom stands on three legs. In the full-kit arrangement the drummer plays open-handed with the left hand on the hi-hat and rack tom. The right hand plays the snare, floor tom and ride. The two paired fills use the left hand on the rack tom and the right on the floor tom. The overhead view at 14.8 s shows the kit from the drummer’s side. The seated G1 keeps its elbows spread wide during transfers.

The studio version seats the pianist at a bench, the drummer on a throne, and the cellist on a chair. The upper strings sit at the left shoulder with the neck in the left hand. The cello sits between the knees with an endpin on the floor. The G1s pluck with their right hands. Both piano pedals remain playable from the bench.

Each G1 carries two articulated five-finger hands. Wuji supplies the meshes, link inertias, joint limits, actuator models and G1 docking adapter. The concert uses four motors per digit, 240 finger motors in total. The pianist plays the melody with the right index. Quartet players curve all five left-hand digits around the neck and pluck with the right index. The drummer closes both Wuji hands around independently simulated mallets. Each hand receives a held position command in radians, and the arm and ankle controllers respond to touch at 200 Hz. The finger servos have the manufacturer's torque limits. The stage uses a nominal adapter registration and printed-adapter density. [Wuji first-generation model and G1 adapter](https://github.com/wuji-technology/wuji-description/tree/9d718e1f9cec3f2916094d2a53d4abc2240505d9/hand) · [Wuji hand and SDK specifications](https://docs.wuji.tech/docs/en/wuji-hand/v1/overview) · [Unitree wrist inertias](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_29dof_rev_1_0.urdf)

Record Newton's visible geometry, rigid-body transforms and microphone signal, then render the performance with Blender 4.5 LTS.

```bash
uv run --extra video python examples/demos/holiday_band/play.py --capture-stage --movie --viz newton --output logs/stage-layout
uv run --extra video python examples/demos/holiday_band/photograph.py logs/stage-layout --proof 0.79 1.708 1.875 2.042 9.8 13.3 15.25 17.4 23.8
uv run --extra video python examples/demos/holiday_band/photograph.py logs/stage-layout --samples 20
uv run --extra video python examples/demos/holiday_band/touch_film.py logs/stage-layout
uv run --extra video python examples/demos/holiday_band/photograph.py logs/stage-layout --motion-study
uv run --extra video python examples/demos/holiday_band/photograph.py logs/stage-layout --piano-study --fps 48
```

At 6.78 s the concert camera cuts to both grips. In the full-kit arrangement this shot shows the first snare-to-ride transfer. The edit later returns to the full sextet. To render an entire recorded concert in Eevee, run `photograph.py logs/stage-layout --engine eevee --samples 16 --fps 20 --width 960`. Cycles remains available for stills and higher-sample movies.

Set `BLENDER` or pass `--blender /path/to/blender` if Blender is outside your PATH. The proof command writes stills to `proofs/`. The movie command writes `jingle-bells-studio.mp4` and includes the recorded acoustic decay. Cycles samples the moving piano arm, Wuji fingers and key hinges from their 1,200 Hz recordings across each exposure. Other rigid bodies use the measured 30 Hz poses. Each concert cut has its own stationary camera. The camera adds lacquer, wood grain, cast plate trim, room furnishings and the printed melody. The companion `jingle-bells-touch.mp4` keeps the same camera edit and stereo audio. Its strip shows the strongest measured index, drum and quartet loads in the preceding 180 ms, their taxel maps, the 100 ms stereo RMS level, and the measured pedal state. The maps use the validity convention from Elle Miller’s draft Isaac Lab wrapper. Gray cells mark a missing reference, an unresolved pressure balance or a depth limit. Each map has a fixed micrometre scale across the take. A ≥ before a load means one or more taxels reached their depth limit. This main-based demo reads the underlying Newton sensor directly. Elle’s companion example demonstrates high-resolution Sharpa fingertip maps on a Flexiv Rizon 4s. [Isaac Lab tactile sensor PR #9502](https://github.com/isaac-sim/IsaacLab/pull/9502) · [Sharpa tactile applications PR #9505](https://github.com/isaac-sim/IsaacLab/pull/9505)

The stereo rig in the picture uses the audience microphone coordinates. For each quartet body, the audio pass follows the measured radiation center through the direct and reflected paths. The first render downloads checksum-pinned, CC0 lighting and surface textures. [Studio HDRI](https://polyhaven.com/a/studio_small_09) · [Stage boards](https://polyhaven.com/a/wood_floor_worn) · [Wood grain](https://polyhaven.com/a/wood_table_001)

## Record and listen

From this Isaac Lab checkout on a CUDA machine, run

```bash
uv run --extra video python examples/demos/holiday_band/play.py --movie --output logs/chamber-concert
```

Play `logs/chamber-concert/jingle-bells.mp4` for the camera cuts and the stereo audience recording. Each camera cut shows the relevant player’s estimated normal force and raw taxel map at the strongest sample in the preceding 250 ms. A second readout names the active instrument surface and shows compression in micrometres. Piano close-ups also show measured pedal angle, the captured pitches and the state of the 69 dampers. The bar number and written dynamic range from piano to fortissimo. Listen for the quiet opening, first tutti, quieter return at bar nine and crescendo into the ending.

`soft-and-strong.wav` isolates repeated notes from the concert. Each pair plays a stroke from a quiet bar and one from a loud bar. The order is piano E4, snare, hi-hat, kick, violin I E5, violin II G3, viola C3 and cello C2. A pair is included when that voice has both markings. Within each pair the microphone position, radiation gain and instrument are identical. The comparison uses strokes nearest each group's median microphone level. The `dynamics` entries in `performance.json` give the clip times, median contact impulse and 100 ms microphone RMS for each group. Short rehearsals only produce comparisons for voices that have both dynamics. Plot these measurements across the whole piece with `uv run python examples/demos/holiday_band/plot_dynamics.py logs/chamber-concert`. The shaded interval in `dynamics.png` marks the quiet return beginning at bar nine.

Omit `--movie` for the interactive Newton viewer or use `--viz none` for an audio-only run. The stereo audio is reconstructed after the physics pass. `--seconds` trims a rehearsal. `--bpm` accepts 60–120. `--spacing` sets the distance between the piano and drum pelvis fixtures in meters. `--listener X Y Z` moves the fixed audience microphone pair. The first run fetches the pinned G1 and Wuji descriptions. Use `--wuji-dir /path/to/wuji-description/hand` with an existing Wuji checkout. Select `--hand stock` to reproduce the seated G1 hand configuration. An existing Menagerie checkout can supply them with `--robot-dir /path/to/mujoco_menagerie/unitree_g1`.

## What runs in Newton

The score commands bounded motor targets. Newton MJWarp advances the robot links, fingers, wrists, working ankles, instruments and tactile contacts at 1,200 Hz. The 200 Hz controllers read back touch. The concert camera plays the recorded body transforms in Cycles. To watch the solver run, launch the following command with the Newton viewer. Its movie records the live viewport as the solver steps.

```bash
uv run --extra video python examples/demos/holiday_band/play.py --viz newton --movie --output logs/conducted-live-newton
```

Newton’s semi-implicit solver advances generalized mass, spring and damper coordinates for the grand wires, quartet strings, drum membranes and cymbal plates at 96 kHz. Loads and displacements couple the vibrating surfaces to the MJWarp contact points once per rigid-body step. Each cymbal also has two passive rotational degrees of freedom at its center felt. The closed hi-hat has much less tilt travel than the ride. The quartet model represents transverse vibration in one direction, with fourteen modes per string. Both string ends remain fixed to the moving instrument case.

The live viewer reconstructs the speaking strings and bronze surfaces from these states. The studio camera uses the same vertex basis and a 4,800 Hz recording of the modal displacements. `string-and-cymbal-motion.mp4` plays a violin pluck and a ride strike at real speed with isolated sound, then shows each in silent slow motion at its simulated size. The ride close-up also uses the 1,200 Hz mount angles. The main film retains the audience stereo microphone and concert tempo.

For the audio pass, Newton integrates the calibrated acoustic resonators’ independent displacement and velocity responses. Linear superposition gives the ring-down at 48 kHz. Measured hammer or mallet impulses and measured string excursion and release excite these responses. Sound reaches each microphone through the direct path and two first reflections. This is a reduced-order acoustic model. The hall has no volumetric air solver. Scenery, illumination and camera optics are visual assets.

```bash
uv run python examples/demos/holiday_band/review_performance.py logs/stage-layout --previous logs/grand-piano-ensemble
```

`performance-review.json` measures the spread of microphone onsets on shared beats, individual score errors, extra contacts, local mesh displacement and cymbal tilt. String endpoints and post-release force are checked against the recorded geometry and contact data. The score times refer to audible attacks. The cello begins loading its string before the beat so that release can coincide with the piano and percussion.

## Piano action

The white key front extends 124 mm from its balance pin. The nominal full travel at that edge is 10.1 mm, and the resting felt-to-string distance is 46 mm. The pianist approaches with the palm facing the keys, plays the melody with the right index, and follows the escaping hammer through to the keybed. The left hand parks over the lap. Quiet and accented strokes reach the same keybed target. The controller starts the quiet follow-through earlier and takes longer to reach the bed. The arm responds to measured fingertip force throughout the press. The acoustic response of the grand scales linearly with measured hammer impulse. After impact the key-mounted backcheck catches the returning hammer. The heels bear on the pedal riser’s rail between pedal presses. The physics recorder saves the rail’s vertical reaction separately for each shoe. [Kawai grand piano regulation manual, pp. 17 and 28](https://kawaius.com/wp-content/uploads/2019/04/Kawai-Grand-Piano-Regulation-Manual.pdf#page=17)

`piano-key-action.mp4` plays a quiet E4 and an accented E4 in succession, then replays each stroke in silent 6× slow motion. Both examples use the same microphone level and camera. The captions show peak fingertip force and instantaneous front-edge travel. Its readout is calculated from the measured hinge angle and the front-edge lever arm. The keyboard section of `performance-review.json` gives the bottom and release of each scored white-key stroke, the hammer’s rise and approach speed, and the time the wire carried hammer load above 0.035 N. A second blow counts separately after a gap longer than 12 ms.

In the accented concert, all 51 piano attacks produced one hammer blow each. Front-edge travel ranged from 10.20 to 10.39 mm. Every key returned within 0.25 mm of its original height. In the 720p concert at 1.875 s the E4 front lip moved 101 pixels while the adjacent D4 lip moved one pixel. The 12 quiet E4s had a median hammer approach speed of 1.83 m/s, compared with 2.68 m/s for the 10 accented E4s. The latter were 2.83 dB louder at the audience microphones over the first 100 ms. The two E4s in the close-up differ by 4.40 dB and register peak fingertip forces of 4.6 N and 13.9 N. Both sostenuto phrases caught E4 after the finger released. The sextet registered all 197 scored entries and 24 incidental string plucks.

The first full-depth take at `8ffb892c0d` in `logs/piano-action` registered all 51 piano notes with one hammer impact per stroke and no incidental piano notes. The measured white-key dips ranged from 10.23 to 10.51 mm, with a median of 10.31 mm. Every front edge returned within 0.25 mm of its baseline. The E4 at 5.09 s dropped 10.42 mm and loaded the wire for 3.3 ms. At the same note in the prior conducted take the values were 6.65 mm and 24.2 ms. Across quiet and loud bars, E4’s median microphone levels differed by 0.11 dB.

## Playing mechanics

* **Grand piano.** The keyboard runs from A0 through C8 at 23.5 mm white-key pitch. Every key has a hinge, a jack pivot, a unilateral let-off cam calibrated by a stationary button, a gravity-return hinged felt hammer and a horizontal string course. Individual key travel raises the modeled felt damper in the bass and middle registers. The jack lifts the knuckle near the flange. The 292 mm shank swings its felt head up to the wire behind the fallboard. The model places the two bearings at the endpoints of the same speaking length and uses the strike position to excite the string modes. The open lid reveals the soundboard and bridge inside the bent rim. Nine Newton taxels follow the factory rubber surface of the Wuji right index finger. The estimated normal force relieves excess travel during a stroke. [Grand action](https://www.yamaha.com/en/musical_instrument_guide/piano/mechanism/mechanism003.html) · [Piano stringing](https://www.yamaha.com/en/musical_instrument_guide/piano/mechanism/mechanism004.html)
* **Drum kit.** The drummer plays snare, rack tom, floor tom, closed hi-hat, ride and kick. A 5 × 5 array of taxels follows the curved striking surface of each 30 mm mallet. Both tips and all five hand-played surfaces use Newton hydroelastic contact. A solid core backs each felt tip, and the model sums the forces on the core and felt at their center of pressure. Peak normal force within each 200 Hz control interval feeds back independently to the corresponding wrist. Crossing the accent-dependent limit triggers the rebound for that stroke. A third 25-taxel array on the kick beater feeds contact force back to the G1's right ankle. The ankle turns a hinged footboard and offset crank that swing the beater into the vertical kick head. The recording uses the signed solver loads and contact locations. [Newton tactile sensor](https://newton-physics.github.io/newton/latest/api/_generated/newton.sensors.SensorTactile.html) · [Jessica Yin's implementation](https://github.com/newton-physics/newton/pull/5733)
* **String quartet.** Each instrument has four independently resonant strings in standard fifths. The speaking lengths are 328 mm for the violins, 370 mm for the viola and 690 mm for the cello. The factory Wuji index fingertip loads the string laterally, releases it and lifts clear for the next note. The modeled pickup point lies 22% of the speaking length from the bridge. A rigid neck mount joins the instrument to the left wrist. Newton carries the modeled case mass and inertia through the arm. Four independent transverse string coordinates move with the instrument. Open-string pitches, string length, tension and linear density determine the notes. [Violin strings](https://www.yamaha.com/en/musical_instrument_guide/violin/mechanism/mechanism002.html) · [Viola](https://www.yamaha.com/en/musical_instrument_guide/violin/structure/structure004.html) · [Cello](https://www.yamaha.com/en/musical_instrument_guide/violin/structure/structure005.html)

Rigid-body dynamics and contact run at 1,200 Hz. The score supplies stroke destinations, accent and timing to bounded robot joint controllers at 200 Hz. The grand wires feed their free displacement back to the Newton contact point. The quartet’s local pluck displacement uses the tension of the two string segments and their triangular effective mass. Newton couples this coordinate implicitly to the moving fingertip. The microphone model takes the measured excursion during contact as its initial amplitude when the finger releases the string. A drum or cymbal contact moves a local mass supported by the bearing edge. An elastic connection transfers force between this mass and the distributed modes. The audio pass excites a separate set of damped radiating modes for each kit piece using the actual impulse and impact radius. The grand takes its excitation from measured hammer strikes. Key and pedal states control the decay. Each quartet string has its own harmonic envelope and body response. The stereo receiver follows the direct, floor and back-wall paths at 48 kHz. The string sources move with the cases, the microphones stay fixed and each source has a fixed gain across dynamics.

The pitch, contact and acoustic models are reduced order. A grand course uses one equivalent wire. The una corda pedal is visual hardware. The kit uses membrane modes, dispersive bronze-plate modes and a snare-side head driven by cavity pressure. The snare wires engage when that head traverses their individual clearances. The hi-hat stays closed. The quartet uses open strings with bridge and body resonances. Bow friction, stopped notes, sympathetic unison beating and room diffraction would require further modeling. Absolute microphone SPL and the nominal material parameters have not been calibrated to a measured instrument.

## Fingertips, feet and instrument surfaces

Two spring-return pedal levers sit under the pianist’s feet on a split extension. The right ankle works the sustain pedal, which lifts all 69 modeled dampers. The left ankle works the sostenuto pedal. Crossing its engagement angle captures the dampers already lifted by their keys. They stay lifted until the lever crosses its release angle. Subsequent notes retain their own key release. Each ankle relieves excess toe pressure while holding a phrase. A rigid backing carries tread loads under the compliant surfaces. The simulation uses measured joint angles for both the string losses and the microphone rendering. [Grand piano pedal mechanisms](https://hub.yamaha.com/pianos/p-acoustic/how-does-a-piano-work/)

At bars three and eleven, listen for E4 ringing underneath the next notes. At the ending, the right pedal lets the final C4 ring. Use `--pedals up` to run the controllers with both piano feet raised. In a scored take, `piano-pedals.wav` isolates piano excerpts wherever a pedal held released keys. Each excerpt plays twice, first with key-operated damping alone and then with the measured pedal states. Both renders use the same recorded hammer excitation, listener and gain. `piano-pedals.png` aligns toe load and lever angle with individual damper states. The plotting command also generates `contact-maps.png`, which shows the player and instrument at the same instant for six playing contacts.

| Location | Newton tactile arrays | Taxels per array |
| --- | ---: | ---: |
| Pianist’s Wuji index fingertip | 1 | 9 |
| Drum mallets and kick beater | 3 | 25 |
| Quartet Wuji index fingertips | 4 | 72 over each curved cap |
| Pianist’s two shoe soles and drummer’s kick sole | 3 | 25 |
| Grand key tops | 88 | 15 near the playing point |
| Hand-played drum surfaces and kick head | 6 | 49 near the strike point |
| Quartet string contact patches | 16 | 84 around four faces |
| Two piano pedal treads and kick footboard | 3 | 55 |

The 124 arrays contain 3,570 taxels and run at 1,200 Hz. The robot controller uses peak measured load over each 200 Hz control interval. The drummer’s ankle responds to the beater. The drummer’s sole and the instrument-side arrays provide independent observations. Instrument patches sample a specified area. The soles use the existing G1 shoe meshes. The Wuji hand configuration requires no additional finger or toe geometry. These simulated pressure arrays require hardware calibration for deployment. Both sides include the raw depth and Newton’s per-taxel status flags in `telemetry.npz`. The instrument-side and player-side estimates can differ because of coverage, material stiffness and limited resolution. The quartet finger controllers use the local force estimate to relieve stroke depth during loading and release. The surface maps also cover the sides of each string contact patch as the finger slides free.

## Instrument listening comparisons

The renderer also writes an audience-microphone stem for the grand, each of the six kit pieces and each quartet seat. To generate level-matched solo excerpts, run the following command after recording the full take.

```bash
uv run --extra video python examples/demos/holiday_band/sound_check.py logs/stage-layout
```

Open `sound-check/index.html` in the take directory. Each row pairs an isolated concert strike or pluck with a held-out acoustic recording of the same instrument and pitch or stroke. The comparison reports third-octave energy overlap, spectral centroid, high-frequency energy and measured fundamental for pitched voices. The comparison clips use equal RMS level. The concert mix preserves force differences. The physical performance uses only the fitted resonance frequencies, decay rates and gains. The reference audio is downloaded separately for comparison.

Calibration and comparison use the University of Iowa Musical Instrument Samples, the Versilian Community Edition open violin G, Glen MacArthur’s Black Pearl kit and Alexander Holm’s Salamander grand piano. Strings use a held-out open note, the kit uses a separate velocity layer, and the piano uses a different pitch. [Iowa strings](https://theremin.music.uiowa.edu/MIS-Pitches-2012/MISViolin2012.html) · [Versilian](https://github.com/sgossner/VSCO-2-CE) · [AVL Drumkits](https://github.com/x42/avldrums.lv2/tree/master/sf2) · [Salamander](https://github.com/tambien/Salamander)

### Prior conducted performance (`92fb86a585`)

The full take registered all 197 written attacks. It also produced 37 incidental attacks, which remain audible. Across the 48 beats with multiple entries, the median interval between first and last arrivals at the microphones was 12.3 ms. The 90th percentile was 52.0 ms. In the earlier arrangement those intervals were 86.5 ms and 260.7 ms. The two arrangements have different voicings and densities. An independent check of the stereo stems found 185 attacks rising clearly above the preceding sound. Across their 44 shared beats the median spread was 14 ms, using a 1 ms RMS envelope and a 10% attack threshold.

On the same note or drum surface, the median level in loud bars rose 6.2 dB for hi-hat, 4.1 dB for viola, 2.9 dB for snare and 2.2 dB for violin I. The kick’s level changed just 0.02 dB. Its estimated peak force rose from 44 N to 83 N while its integrated beater impulse stayed near 0.52 N·s.

On the first violin I E5, the recorded wire bent 1.11 mm and both ends stayed fixed. During the first 45 ms after release its fundamental coordinate oscillated at about 655 Hz with zero fingertip contact force. On the first ride strike the bronze mesh flexed 0.56 mm relative to the carrier. The largest mount tilt in the performance was 10.18 degrees for the ride and 0.96 degrees for the closed hi-hat. `vibration-evidence.png` plots the measured signals around the pluck and strike.

### Earlier bare-fingertip performance (`bb37d7275b`)

All 227 scored attacks registered on both the player and instrument in the 38.49-second film. The largest onset error was 37.5 ms on the kick. The simulation also recorded 56 incidental contacts, primarily neighboring strings brushed by the wider fingertips. The render retains these contacts. The two sostenuto phrases each caught E4.

In the level-matched excerpts, 86% of closed hi-hat energy and 41% of ride energy fell above 2 kHz. Both toms were below 1%. The five measured piano and quartet fundamentals were within 2.3 Hz of the reference performances. The string body models still differ in decay. For example, the cello’s C2 released half its measured sound energy sooner than the reference cello. These comparisons use the actual strokes and pedal states of the take and describe relative microphone pressure. The full report includes the two envelope measurements for every instrument.

## Previous Wuji concert take with attached contact tips

The earlier recording is preserved on `demo/newton-holiday-studio` at `140f2b41b1`.


The 38.49-second seated performance matched all 227 scored attacks. The largest onset error was 41.2 ms on the kick. Each scored attack registered a resolved Newton touch on the player and the instrument. Nine additional attacks sounded, four G3s on violin I, four C3s on viola, and one piano A4. The concert audio includes them. Maximum measured quartet string displacement at the pick was 11.3 mm. Offline replay reproduced all 7,298 controller updates on 52 G1 axes and verified all 240 Wuji finger setpoints against the recorder.

| Repeated stroke | Soft median peak touch | Strong median peak touch | Change in median 100 ms microphone level |
| --- | ---: | ---: | ---: |
| Piano E4 | 3.4 N | 9.8 N | +1.5 dB |
| Snare | 26.3 N | 48.1 N | +2.6 dB |
| Hi-hat | 17.7 N | 45.1 N | +27.7 dB |
| Kick | 63.0 N | 78.1 N | +6.0 dB |

The left shoe engaged sostenuto at 5.10 s and 22.24 s. It caught E4 both times and held its damper for 1.93 s and 1.99 s after key release. The right shoe engaged sustain in six phrases.

## Seated stock-hand reference

With `--hand stock` the seated reference matched all 227 scored onsets and recorded zero extra attacks. The largest timing error was 41.2 ms. Across the sixteen quartet strings, peak absolute displacement at the pick stayed within 5.5 mm. Repeated soft and strong strokes differed by 5.1 dB on piano E4, 4.1 dB on snare, 14.7 dB on hi-hat and 6.0 dB on kick. These figures come from the stereo microphone in the default layout.

## Earlier fixture-mounted performance

The v3 take at `ba573e06c0` used stage-mounted strings and higher pelvis fixtures. Its 38.49-second CUDA recording matched all 227 scored attacks within 32.2 ms. Each registered a resolved Newton touch on the player and on its playing surface. Four additional contacts sounded, two on cello C2, one on violin II G3 and one on piano E4. The right mallet, drummer’s sole, violin I pick and viola pick reached their depth limit on some individual taxels. The raw telemetry preserves those flags. The receiving-side string readings peaked near 1.1 µm, within the 2 µm search tolerance. They identify contact, with limited precision on its magnitude. Absolute force estimates require bench calibration.

At 5.12 s and 22.26 s, the sostenuto mechanism caught E4. It held the released key’s damper for 1.92 s and 1.95 s respectively. All 69 dampers lifted together during six right-pedal phrases. In the first isolated comparison, the microphone level 80–180 ms after releasing E4 rose 12.8 dB with sostenuto. The corresponding increase during the first sustain phrase was 28.9 dB. Independent playback of both raised feet for 5.6 s left every damper under its key’s control.

Across repeated soft and strong attacks, median 100 ms microphone levels rose 6.1 dB on piano E4, 3.9 dB on the snare, 13.5 dB on the hi-hat and 3.0 dB on the kick. The master peaked at 0.833 on a full-scale amplitude of 1. Offline replay reproduced all 7,298 control updates across 52 motor axes. The earlier ensemble with visual piano pedals is preserved at `af76d7b1a9`.

## Inspect and replay

| File | Contents |
| --- | --- |
| `jingle-bells.wav` | Full stereo microphone capture, floating-point PCM |
| `stems/*.wav`, `sound-check/index.html` | Individual stereo instruments and level-matched listening comparisons |
| `soft-and-strong.wav` | Matched-instrument listening comparisons from the same take |
| `piano-pedals.wav` | Isolated key-only and pedaled piano comparisons |
| `performance.json` | Per-part score matches, extra contacts, onsets, impulses, measured dynamics and sensor limits |
| `telemetry.npz` | Signed contact and transmitted modal forces in N, world contact locations in m, raw taxel deformation in m, flags, drum and finger force estimates, instrument coordinates, damper states, robot targets and encoders in rad |
| `stage.json`, `geometry.npz`, `body-poses.npz` | Visible shapes, indexed triangle meshes and measured xyz/xyzw body transforms at 30 Hz when stage capture is enabled |
| `controller.json` | Score, joint names, full initial posture, stroke paths, release poses, fixture targets and asset revision |

The on-screen force is a taxel-based estimate integrated over the sampled skin. The separate Newton contact resultant can show brief peaks as a finger unloads. The take records depth-limited taxels, which bound the corresponding force estimates. Both measurements need bench calibration before they can set physical force limits.

An attack matches at most one expected event of the same pitch and instrument within 120 ms. The report groups closely spaced rebounds. The renderer and onset report use the same contact threshold and rebound window. Incidental contacts that meet these criteria also sound. The report records touch onset, acoustic emission and microphone arrival separately.

Replay the recorded tactile signals through the exported G1 motor mapping with

```bash
uv run python examples/demos/holiday_band/bench.py logs/chamber-concert
```

The bench player covers 52 motor axes across six G1s, including both pianist ankles and the drummer’s right ankle. It writes position targets into an application-owned Unitree HG command. Both pedal players need lower-body control authority. The hardware application supplies transport, gains, encoder monitoring, control-mode handover and motor limits. The fixed pelvis origins are 633 mm high for piano, 536 mm for drums and cello, and 793 mm for the upper strings. The plan exports the measured pelvis frames, the four instrument-to-left-wrist registrations in `fixture_frames`, and payload gravity feedforward in `holding_effort_Nm`. The hardware application must maintain the support posture and these holding efforts on the stationary joints. The replay adapter writes feedforward for the moving arm axes. A Wuji performance also exports the twelve wrist-to-palm registrations and each hand’s actuator positions in native thumb-to-little, four-joint order. `bench.wuji_positions(plan, role, side)` returns the 5 × 4 position command in radians for a separately owned Wuji device. Passing the current simulation time as the fourth argument includes the commanded stick release. The drum arm replay accepts two seven-axis corrections from the tool tracker. Newton logs all 240 finger encoders at 200 Hz. The simulated fingertip arrays sample the manufacturer’s existing rubber contact surface. A physical pressure readout requires a calibrated sensing system in the hand. `controller.json` provides fixture locations and registration targets in stage coordinates. Dimensions for the cases, stroke surfaces, mallets and pedal linkage are in `instruments.py`, `players.py` and `lutherie.py`. [Unitree SDK arm mapping](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/example/g1/high_level/g1_arm7_sdk_dds_example.py)

Physical transfer needs matching fixtures and tooling, independent load-cell and displacement calibration of the playing interfaces, bench measurements of action travel and acoustic decay, and validation on the mounted robots. The simulation uses nominal G1 gains and open-source G1 inertias and geometry. A free-standing performance also requires a balance controller. [Pinned G1 asset and license](https://github.com/google-deepmind/mujoco_menagerie/tree/a03e87bf13502b0b48ebbf2808928fd96ebf9cf3/unitree_g1)
