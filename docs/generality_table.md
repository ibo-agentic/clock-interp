# Generality table: every non-clock and generality test (facts only; 2026-11-28)

All numbers are copied from the named report files; nothing was re-run. Pre-registered verdicts are quoted as computed. Models: Qwen-3B = Qwen2.5-VL-3B, Qwen-7B = Qwen2.5-VL-7B, IVL-2B / IVL-8B = InternVL3-2B / 8B, G-4B / G-12B = Gemma-3-4B-it / 12B-it.

## 1. Trigger features (definitions used in this table)
- **(a) target named first:** the value that belongs in the SECOND slot of the requested answer format is stated first (clock HH:MM: the minute; MM/DD: the day; (x, y): y; home-away: away; $D.CC: the cents source; box-count: the egg source).
- **(b) shared role-free phrase:** both values are introduced by the same phrase that does not itself name the role, so the words right before each value are identical (clock: "... is pointing at **the number** N" / "... is pointing at **the number** H"). Marked "no" when the role noun stands directly before the value ("the month is 3"), and "partial" when a shared word sits between the role noun and the value but no role-free noun ("the home team scored 3" / "the away team scored 7").
- **(c) conversion:** the stated value must be transformed before it is written (clock: hand number x 5; money: nickels x 5; eggs: dozens x 12).
- The clock reference cell A has all three; it is listed first for comparison.

## 2. Tests, prompts and features
| Test (notebook) | Exact value clauses (example values) | (a) | (b) | (c) | Keys | Pre-registered verdict | Source |
|---|---|---|---|---|---|---|---|
| **Clock reference, cell A** (FIN-1/2; = b2 prompt) | "The long minute hand is pointing at the number 7, and the short hour hand is pointing at the number 3." + "What time does the clock show? Answer only in HH:MM format." | yes | yes | yes | 432 | (reference; F1: conversion x order interaction) | `results/final/final_round_report.txt` |
| Order flip, cell B / OG "flipped" (OG) | "The short hour hand is pointing at the number 3, and the long minute hand is pointing at the number 7." + same tail | **no** | yes | yes | 432 | recency reading (Qwen-3B, IVL-2B, G-4B); Qwen-7B not scored | `results/order_generality/order_generality_report.txt` |
| Date, month first (OG part 2 = battery text) | "The month is 3 and the day is 7. Write the date as MM/DD." | no | no | no | 336 | OG date prediction NOT supported; battery P-1 not evaluable (floor) | OG report part 2; `results/battery/battery_report.txt` §1, §4 |
| Date, day first | "The day is 7 and the month is 3. Write the date as MM/DD." | **yes** | no | no | 336 | as above | as above |
| Coordinates, x first (battery) | "x is 3 and y is 7. Write the point as (x, y)." | no | no | no | 324 | P-1 not evaluable (floor) | battery report §1, §4 |
| Coordinates, y first | "y is 7 and x is 3. Write the point as (x, y)." | **yes** | no | no | 324 | as above | as above |
| Scoreboard, home first (battery) | "The home team scored 3 and the away team scored 7. Write the score as home-away using digits only." | no | partial | no | 324 | P-1 not evaluable (floor) | battery report §1, §4 |
| Scoreboard, away first | "The away team scored 7 and the home team scored 3. Write the score as home-away using digits only." | **yes** | partial | no | 324 | as above | as above |
| Battery image conditions (matching / blank image; same text prompts as above, both orders) | the date / coordinates / scoreboard clauses above, with a matching or a blank image attached | as above | as above | no | half keys x 2 orders: 336 (date), 324 (coords, score) | P-4 not evaluable (no scorable cell) | battery report §7, §7b |
| Money RC: reorder + conversion (FIN-1/2) | "There are 7 nickels and 3 dollars. Write the amount as $D.CC." | **yes** | no | **yes** | 288 | F2 money NOT supported | `results/final/final_round_report.txt` part 2 |
| Money RN: reorder, no conversion | "There are 35 cents and 3 dollars. Write the amount as $D.CC." | **yes** | no | no | 288 | (F2 comparison cell) | as above |
| Money IC: in order + conversion | "There are 3 dollars and 7 nickels. Write the amount as $D.CC." | no | no | **yes** | 288 | (F2 comparison cell) | as above |
| Money IN: in order, no conversion | "There are 3 dollars and 35 cents. Write the amount as $D.CC." | no | no | no | 288 | (F2 comparison cell) | as above |
| Eggs RC: reorder + conversion | "There are 7 dozen eggs in box 3. Write it as box number-egg count." | **yes** | no | **yes** | 288 | F2 eggs NOT supported | as above |
| Eggs RN | "There are 84 eggs in box 3. Write it as box number-egg count." | **yes** | no | no | 288 | (F2 comparison cell) | as above |
| Eggs IC | "Box 3 holds 7 dozen eggs. Write it as box number-egg count." | no | no | **yes** | 288 | (F2 comparison cell) | as above |
| Eggs IN | "Box 3 holds 84 eggs. Write it as box number-egg count." | no | no | no | 288 | (F2 comparison cell) | as above |
| Describe with images, minute first (existing; clock task) | "Look at the clock. Which number is the long minute hand pointing at? Then which number is the short hour hand pointing at? Finally give the time as HH:MM." (values come from the image) | yes | yes | yes | 480 | (reference for D-1 / D-2) | final round report part 4 |
| Describe with images, hour first (FIN-3; clock task) | "Look at the clock. Which number is the short hour hand pointing at? Then which number is the long minute hand pointing at? Finally give the time as HH:MM." | **no** | yes | yes | 480 | D-1 NOT supported (all 3); D-2 supported Qwen-3B, not IVL-2B, not scored G-4B | as above |
| Image reading, error share (part 5; clock task) | behaviour: "What time does this clock show? Answer only in HH:MM format." (no value in text); describe: the minute-first prompt above | n/a (no value in text) / yes | n/a / yes | yes | 500 / 480 | descriptive, no prediction | `results/mechanism_E0/image_role_errors_report.txt`, `image_role_errors.csv` |

Money and eggs keys: money D 1-24 x N 1-12 (C = 5N); eggs B 1-36 x K 1-8 (E = 12K). Example values above use 3 and 7 (money: N = 7 nickels -> C = 35; eggs: K = 7 dozen -> E = 84).

## 3. Results per model

### 3a. Order flip (OG; text clock prompt, 432 keys; RB = minute slot = (H mod 12) x 5 and not correct, OG definition; S = full swaps)
| Model | Order | Parse % | Whole-time % | S | One-way leaks | RB | Verdict |
|---|---|---|---|---|---|---|---|
| Qwen-3B | original / flipped | 100 / 100 | 63.4 / 84.7 | 34 / 6 | 6 / 0 | 40 / 6 | recency reading |
| IVL-2B | original / flipped | 100 / 100 | 49.1 / 73.1 | 44 / 0 | 70 / 8 | 117 / 8 | recency reading |
| G-4B | original / flipped | 88.9 / 89.1 | 27.5 / 49.3 | 118 / 6 | 13 / 5 | 132 / 12 | recency reading |
| Qwen-7B | original / flipped | 100 / 100 | 96.5 / 98.4 | 4 / 0 | 0 / 0 | 6 / 0 | not scored (RB < 20) |
Source: `results/order_generality/order_generality_report.txt`.

### 3b. Battery, text only (full keys per order; correct %; swaps = the two values exchanged; leaks = one value copied into the other slot (1->2 / 2->1); ties u = v excluded)
| Model | Date M-first / D-first: parse %, correct %, swaps, leaks | Coords x-first / y-first | Score home-first / away-first |
|---|---|---|---|
| Qwen-3B | 100 / 100; 100 / 100; 0 / 0; 0 / 0 | 100 / 100; 100 / 100; 0 / 0; 0 / 0 | 100 / 100; 99.7 / 100; 1 / 0; 0 / 0 |
| IVL-2B | 100 / 100; 99.4 / 97.3; 1 / 9; 1 / 0 | 100 / 100; 100 / 100; 0 / 0; 0 / 0 | 100 / 98.8; 100 / 98.5; 0 / 0; 0 / 1 |
| G-4B | 100 / 100; 100 / 100; 0 / 0; 0 / 0 | all 100; 0 swaps; 0 leaks | all 100; 0; 0 |
| Qwen-7B | 98.8 / 94.0; 98.8 / 92.3; 0 / 1; 0 / 0 | all 100; 0; 0 | all 100; 0; 0 |
| IVL-8B | 99.7 / 94.3; 99.4 / 92.3; 0 / 0; 0 / 0 | all 100; 0; 0 | all 100; 0; 0 |
| G-12B | all 100; 0; 0 | all 100; 0; 0 | all 100; 0; 0 |
Pooled swaps + leaks per task (both orders, 612-648 key-orders): 0-1 for every model except IVL-2B date 11 (10 swaps + 1 leak); no cell reaches the floor of 20. Verdicts: P-1 not evaluable (floor) for date, coords and score; P-2 and P-4 no scorable cell; P-3 no order effect >= 5 points; battery verdict "role errors were found only in clock-like tasks; nothing more is claimed"; OG date prediction (small models swap more than Qwen-7B) NOT supported. Source: `results/battery/battery_report.txt` §1, §3-§6; `results/order_generality/order_generality_report.txt` part 2.

### 3c. Battery, with images (half keys, both orders pooled; correct % / swaps / leaks / unparsed)
| Model | Date: text (half keys) / matching / blank | Coords | Score |
|---|---|---|---|
| Qwen-3B | 100% / 0 / 0 / 0 in all three | same | same |
| IVL-2B | 97.9% / 6 / 1 / 0; **83.0% / 39 / 0 / 18**; 98.8% / 4 / 0 / 0 | 100% / 0 / 0 / 0 in all three | 99.4% / 0 / 0 / 2; 100% / 0 / 0 / 0; 99.1% / 3 / 0 / 0 |
| G-4B | 100% / 0 / 0 / 0 in all three | same | same |
| Qwen-7B | 94.6% / 0 / 0 / 14; 100%; 100% (0 swaps) | 100%, 0 | 100%, 0 |
| IVL-8B | 96.7% / 0 / 0 / 8; 100%; 100% (0 swaps) | 100%, 0 | 100%, 0 |
IVL-2B date with the matching image is not interpretable (parse < 90%, validity S3). P-4 not evaluable (no small model with probe >= 50% and >= 10 text swaps). Source: battery report §2, §7, §7b.

### 3d. Money and eggs (288 keys per cell; RB = leaks + swaps + other answers whose slot 2 is the slot-1 number converted or copied; ambiguous keys excluded: money D = N or D = 5N, eggs B = K or B = 12K)
| Model | Task | RC parse % / correct % / RB | RN | IC | IN | Verdict |
|---|---|---|---|---|---|---|
| IVL-2B | money | 99.3 / 7.3 / 27 | 84.7 / 52.8 / 48 | 92.0 / 6.9 / 9 | 99.7 / 97.6 / 1 | F2 does not hold (RN > RC; reordering alone suffices) |
| G-4B | eggs | 100 / 56.9 / 2 | 100 / 97.6 / 0 | **74.0** / 43.4 / 0 (not interpretable) | 85.8 / 85.8 / 0 | F2 does not hold (RC < 20) |
| Qwen-7B (reference) | eggs | 82.3 / 81.6 / 0 | 97.9 / 97.9 / 0 | 100 / 100 / 0 | 100 / 100 / 0 | descriptive |
| Qwen-3B money, Qwen-3B eggs, IVL-2B eggs, G-4B money, Qwen-7B money | | not run: task smoke gate failed (pre-registered skip) | | | | not evaluable |
F2 money and F2 eggs: NOT supported (1 of 3 small models has data per task). Source: `results/final/final_round_report.txt` part 2.

### 3e. Hour-first describe with images (480 data_positions clocks; RB = final minute = 5 x (H mod 12) or H and not the truth, keys N = H or H = 5N excluded)
| Model | Minute-first: final right / RB | Hour-first: final right / RB | D-1 (RB drops > 50%) | D-2 (wrong-given-both >= 10 points lower) |
|---|---|---|---|---|
| Qwen-3B | 36 / 42 | 23 / 65 | NOT supported | supported (70.5% -> 52.1%; 122 -> 48 clocks) |
| IVL-2B | 161 / 72 | 173 / 64 | NOT supported | NOT supported (0.7% -> 8.5%) |
| G-4B | 15 / 30 | 15 / 34 | NOT supported | not scored (17 both-right clocks) |
Parse: hand numbers 100% and final HH:MM >= 98.5% (tolerant). Source: `results/final/final_round_report.txt` part 4.

### 3f. Image reading, error share (geometric classes, +/-3 minutes; swap = final hour = the minute-hand number and final minute near 5 x hour-hand position; leak = final hour right and minute near that value)
| Model | Behaviour (500): correct / swaps / leaks / share of errors | Describe final answer (480): correct / swaps / leaks / share |
|---|---|---|
| Qwen-3B | 9 / 32 / 3 / 7.1% | 36 / 20 / 6 / 5.9% |
| Qwen-7B | 63 / 15 / 22 / 8.5% | 243 / 9 / 36 / 19.0% |
| IVL-2B | 44 / 17 / 40 / 12.5% | 161 / 45 / 50 / 29.8% |
| IVL-8B | 49 / 44 / 32 / 16.9% | 221 / 12 / 39 / 19.7% |
| G-4B | 2 / 11 / 19 / 6.0% | 15 / 11 / 9 / 4.3% |
| G-12B | 14 / 51 / 18 / 14.2% | 101 / 121 / 29 / 39.6% |
Share = (swaps + leaks) / (n - correct). Above the permutation chance level in every model (95th percentiles in the report). Descriptive, no prediction. Source: `results/mechanism_E0/image_role_errors.csv`, `image_role_errors_report.txt`.

## 4. Did any non-clock test contain all three trigger features?
**No.** No non-clock test had (a) target first, (b) a shared role-free phrase and (c) a conversion together:
- **Date, coordinates, scoreboard (text and image, OG and battery):** the slot-2-first orders have (a) only; none has a conversion (c); none introduces the values with a role-free phrase — the role noun stands right before the value ("the day is 7", "y is 7"); the scoreboard shares "team scored" but names the role two words before the value (partial (b)).
- **Money RC and eggs RC:** (a) and (c), but no shared phrase (b): each value carries its own unit noun ("7 nickels", "3 dollars"; "7 dozen eggs", "box 3"). RN has (a) only, IC (c) only, IN none.
- **The clock tests in this table** (order flip B, hour-first describe, image reading) are not non-clock tests: cell B and the hour-first describe prompt have (b) and (c) but not (a); the minute-first describe prompt has all three (it is the clock failure itself); image reading states no value in text.
- Consequence (fact of the design, not a verdict): the generality tests did not test the combination of features present in the clock prompt, so their null results do not show that the clock failure is clock-specific content; they show that each feature alone, or (a) + (c) without (b), did not produce role errors at the floor of 20 in these models (the one exception, InternVL3-2B money, comes from reordering alone: RN 48 > RC 27).
