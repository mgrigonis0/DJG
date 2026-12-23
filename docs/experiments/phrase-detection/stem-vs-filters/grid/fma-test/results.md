# Grid (PR 19 code, unchanged) on the 51 FMA test tracks

None of these tracks has been checked by ear. Pipeline: djg_fast (as in the app), then grid16 / phrase_starts from PR 19 (commit 8f91aae).

| Warning sign | Test tracks (of 51) | Own 14 tracks |
| --- | --- | --- |
| No warning sign (no restart, grid beats any shifted grid by 60%+) | 30 | 9 |
| Bars 1-3 beats long (beat tracker) | 9: 01, 02, 15, 27, 35, 38, 40, 43, 46 | 7 with 1-2 such bars |
| Tempo 3:2 / 2:3 off the reference list | 7: 13, 35, 41, 43, 46, 47, 50 | - |
| Restart of 4 or 12 beats | 13 restarts on 12 tracks: 02, 05, 15, 19, 20, 28 (x2), 34, 35, 36, 42, 46, 49 | 0 |
| Restart of 8 beats | 3: 21 (3:27), 30 (2:26), 48 (2:48) | 3 (Jam El Mar, Miss Kittin, Masarima) |
| Shifts that cancel out | 2: 40 (1:33), 44 (2:15) | 1 (Mutsumi) |
| Grid margin under 40% | 1: 43 (-15%, a shifted grid fits better) | 1 (Mutsumi 35%) |
| 3+ of ~10 strong changes miss even the 8-beat count | 10: 00, 19, 27, 28, 30, 35, 40, 41, 42, 43 | 1 (Lazywax) |

Median grid margin: 83% test vs 88% own. Strong changes on the grid: 78% test vs 83% own; on the 8-beat count: 85% vs 87%.

Known wrong (by the code's own measures): 43 UltraCat (a grid shifted by a bar fits better than the chosen one); 15 Our Ego (the 4:08 restart contains a 1-beat bar at 4:10, so it comes from the bar counter slipping).

Dropped check: "which beat of the bar do changes hit" flagged 8 tracks, but it also flags Miss Kittin, which was checked by ear, so it is too weak to use.

Pictures: 1-beat-glitch-our-ego.png, 2-four-beat-restarts-bmx-hero.png, 3-eight-beat-restart-citylife.png, 4-cancelled-arrepio.png, 5-no-grid-fits-unexpected.png.
