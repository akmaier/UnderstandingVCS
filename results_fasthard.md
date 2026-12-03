# FASTHARD sweep — jit engine vs xitari

`tools/fasthard_sweep.py`: FASTHARD boot (construction probe, 60 NOOP + 4 RESET) + env steps of breakout_random_actions; RAM 30 frames, screen 60 frames vs xitari `trace_dump`.

**RAM bit-exact: 64/64; screen pixel-exact: 64/64.**

| game | RAM max b/f | RAM first div | screen max px/f | screen first div | worst | boot s | run s |
|---|---|---|---|---|---|---|---|
| air_raid | 0 | — | 0 | — | — | 31 | 14 |
| alien | 0 | — | 0 | — | — | 34 | 14 |
| amidar | 0 | — | 0 | — | — | 29 | 14 |
| assault | 0 | — | 0 | — | — | 25 | 16 |
| asterix | 0 | — | 0 | — | — | 30 | 18 |
| asteroids | 0 | — | 0 | — | — | 16 | 11 |
| atlantis | 0 | — | 0 | — | — | 26 | 19 |
| bank_heist | 0 | — | 0 | — | — | 23 | 13 |
| battle_zone | 0 | — | 0 | — | — | 30 | 17 |
| beam_rider | 0 | — | 0 | — | — | 29 | 15 |
| berzerk | 0 | — | 0 | — | — | 22 | 12 |
| bowling | 0 | — | 0 | — | — | 28 | 16 |
| boxing | 0 | — | 0 | — | — | 31 | 17 |
| breakout | 0 | — | 0 | — | — | 30 | 12 |
| carnival | 0 | — | 0 | — | — | 25 | 12 |
| centipede | 0 | — | 0 | — | — | 29 | 16 |
| chopper_command | 0 | — | 0 | — | — | 31 | 16 |
| crazy_climber | 0 | — | 0 | — | — | 24 | 19 |
| defender | 0 | — | 0 | — | — | 22 | 13 |
| demon_attack | 0 | — | 0 | — | — | 29 | 15 |
| double_dunk | 0 | — | 0 | — | — | 26 | 14 |
| elevator_action | 0 | — | 0 | — | — | 25 | 13 |
| enduro | 0 | — | 0 | — | — | 32 | 16 |
| fishing_derby | 0 | — | 0 | — | — | 31 | 19 |
| freeway | 0 | — | 0 | — | — | 31 | 17 |
| frostbite | 0 | — | 0 | — | — | 29 | 15 |
| gopher | 0 | — | 0 | — | — | 27 | 15 |
| gravitar | 0 | — | 0 | — | — | 26 | 16 |
| hero | 0 | — | 0 | — | — | 31 | 16 |
| ice_hockey | 0 | — | 0 | — | — | 37 | 18 |
| jamesbond | 0 | — | 0 | — | — | 20 | 16 |
| journey_escape | 0 | — | 0 | — | — | 21 | 20 |
| kangaroo | 0 | — | 0 | — | — | 22 | 14 |
| krull | 0 | — | 0 | — | — | 23 | 15 |
| kung_fu_master | 0 | — | 0 | — | — | 28 | 17 |
| montezuma_revenge | 0 | — | 0 | — | — | 35 | 19 |
| ms_pacman | 0 | — | 0 | — | — | 27 | 13 |
| name_this_game | 0 | — | 0 | — | — | 31 | 16 |
| pacman | 0 | — | 0 | — | — | 27 | 14 |
| phoenix | 0 | — | 0 | — | — | 28 | 16 |
| pitfall | 0 | — | 0 | — | — | 33 | 16 |
| pong | 0 | — | 0 | — | — | 31 | 17 |
| pooyan | 0 | — | 0 | — | — | 30 | 15 |
| private_eye | 0 | — | 0 | — | — | 36 | 15 |
| qbert | 0 | — | 0 | — | — | 36 | 18 |
| riverraid | 0 | — | 0 | — | — | 34 | 22 |
| road_runner | 0 | — | 0 | — | — | 28 | 15 |
| robotank | 0 | — | 0 | — | — | 34 | 15 |
| seaquest | 0 | — | 0 | — | — | 30 | 15 |
| skiing | 0 | — | 0 | — | — | 29 | 16 |
| solaris | 0 | — | 0 | — | — | 33 | 18 |
| space_invaders | 0 | — | 0 | — | — | 31 | 15 |
| star_gunner | 0 | — | 0 | — | — | 19 | 11 |
| surround | 0 | — | 0 | — | — | 31 | 15 |
| tennis | 0 | — | 0 | — | — | 32 | 17 |
| time_pilot | 0 | — | 0 | — | — | 25 | 16 |
| tutankham | 0 | — | 0 | — | — | 29 | 16 |
| up_n_down | 0 | — | 0 | — | — | 32 | 17 |
| venture | 0 | — | 0 | — | — | 30 | 14 |
| video_pinball | 0 | — | 0 | — | — | 31 | 17 |
| videochess | 0 | — | 0 | — | — | 34 | 19 |
| wizard_of_wor | 0 | — | 0 | — | — | 26 | 13 |
| yars_revenge | 0 | — | 0 | — | — | 19 | 14 |
| zaxxon | 0 | — | 0 | — | — | 32 | 14 |
