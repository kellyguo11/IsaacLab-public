# One Agile ONE SN policy for both violins

[Watch the 54-second learning film](../../media/shared-violin-learning.mp4). It shows four actual checkpoints playing the same *Lightly Row* duet, followed by the frozen policy playing the opening of *Jingle Bells*. The right-hand close-up replays the measured Newton joint positions. The violin audio comes from recorded string contact, mixed with the same four-player backing at each attempt.

| Training observations available to the learner | Precise releases out of 16 | Penalties | Points |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 16 | −16 |
| 2 | 8 | 8 | 0 |
| 6 | 12 | 4 | 8 |
| 8 | 16 | 0 | +16 |
| 288 | 16 | 0 | +16 |

A correct string release within 35 ms earns one point. An off-time release, missed cue or extra release costs one point. The overlay matches each release to at most one written note and displays signed timing error. This is a game score. Learning also rewards the requested contact impulse. The two and six observation snapshots show partial coverage; the eight and 32 observation snapshots are also included in the [results](validation.json).

## Inputs, training and transfer

The Agile configuration uses the same 328 mm scale, string spacing, tuning, and actuator interface at both violin desks. The learned action table is indexed only by string and velocity. Its 4 × 3 × 7 entries describe the temporal width, timing advance and five spatial stroke offsets at each dynamic anchor. The score reader supplies the string, onset, neighboring notes and velocity. Geometric inverse kinematics maps the local stroke to the seven right-arm joints. Newton MJWarp integrates the bounded motor efforts at 1,200 Hz.

The trainer explores 18 candidate strokes on four strings twice at each of two desks. Each station gets a separately seeded random order and random inter-onset intervals. The learner pools 288 physical observations and retains the action with the highest empirical reward for each string and velocity. The initial policy hovers above the strings. Every snapshot uses just the indicated prefix of observations. No score file, station ID, song ID, demonstration or older policy enters the learner.

The playback interface accepts a monophonic Standard MIDI part with tempo changes, rests, repeated pitches and varying dynamics. Its current technique is open-string pizzicato on G3, D4, A4 and E5. A score outside the available pitches reports the offending notes. Bowed notes, stopped notes and simultaneous chords require additional physical skills.

## Reproduce

Set `agile_mjcf` to the full-hands Wuji Agile MJCF from asset revision `a6d31fae7f62a0178f5a35de4011c542995e6b8e`. The original run used the same Newton CUDA environment as the [band checkpoint](../agile-score/README.md).

```bash
band=examples/demos/holiday_band
run=(uv run --with 'mido==1.3.3' python)
"${run[@]}" "$band/agile_score_policy.py" train violin "$agile_mjcf" logs/violin-training --seed 1429
"${run[@]}" "$band/agile_score_policy.py" play violin_1 "$agile_mjcf" logs/first \
    --score "$band/scores/sight-reading-violin-duet.mid" --channel 7
"${run[@]}" "$band/agile_score_policy.py" play violin_2 "$agile_mjcf" logs/second \
    --score "$band/scores/sight-reading-violin-duet.mid" --channel 13
```

Both play commands resolve the same shipped `violin-288.npz`. Supply `--weights logs/violin-training/violin-288.npz` to play a fresh training run. Exchange the channel arguments to swap parts between desks. Channel numbers on the CLI run from 1 to 16. Omitting the channel uses the existing band arrangement convention.

The [validation MIDI](../../scores/sight-reading-violin-duet.mid) has independent 18-note parts on channels 7 and 13 and tempo changes through 92, 128, 80 and 146 BPM. Both desks played each part with no extras. Both also played their assigned parts in *Lightly Row*, *Hot Cross Buns* and *Jingle Bells* with the same frozen weights. The measurements come from independent fixture-mounted Newton stations sharing score time.

To regenerate the film, record the checkpoints used in playback and on the scorecard at each desk. The renderer takes a backing directory with the piano, drum, viola and cello recordings for each piece. These can be regenerated with `agile_score_policy.py play` using the published band weights.

```bash
root=logs/violin-film
for desk in violin_1 violin_2; do
    for stage in 000 002 006 008 288; do
        "${run[@]}" "$band/agile_score_policy.py" play "$desk" "$agile_mjcf" "$root/replay/$stage/$desk" \
            --score "$band/scores/lightly-row-backbeat.mid" --weights "$band/policies/shared-violin/violin-$stage.npz"
    done
    "${run[@]}" "$band/agile_score_policy.py" play "$desk" "$agile_mjcf" "$root/test/jingle-bells-pizzicato/$desk" \
        --score "$band/scores/jingle-bells-pizzicato.mid"
done
for score in lightly-row-backbeat jingle-bells-pizzicato; do
    for desk in piano drums viola cello; do
        "${run[@]}" "$band/agile_score_policy.py" play "$desk" "$agile_mjcf" "$root/backing/$score/$desk" \
            --score "$band/scores/$score.mid"
    done
done
MUJOCO_GL=egl "${run[@]}" "$band/violin_learning_film.py" "$agile_mjcf" "$root" "$band/scores" \
    "$root/backing" "$root/shared-violin-learning.mp4"
```

To film another score, record its checkpoint playbacks in the same directory structure and pass its filename stem to `--audition`. Use `--transfer` for the second piece and `--duet-only` to omit the backing. The renderer reads the selected channel from each desk's evaluation and derives the cue count and points from that take.
