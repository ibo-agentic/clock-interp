# HANDOVER FACTS — clock-interp (verified fact sheet, 2026-11-28)

**How to read the citations.** Every number is followed by its source in brackets. `F§n` = `FINDINGS.md` section n; `F§1 row "X"` = the row of the table in that section; `P:<label>` = the entry of the deviations log in `PREREG_MECHANISM.md` with that label (for example `P:31st` = "thirty-first entry"; the early entries have no ordinal, so the date and the label in the file are used, e.g. `P:2026-11-05 post-run`); `README` = `README.md`; other files are given by path. Numbers were copied from these files on 2026-11-28, not from memory. Where a file contradicts another, both are named (section 9). "Not run" and "pending" mean that no result file exists.

---

## 1. Project summary (5 lines)
1. Question: why do vision-language models misread analog clocks, and is the failure perceptual or in the language side? [README; F§10]
2. Six models in three families with two sizes each: Qwen2.5-VL-3B/7B, InternVL3-2B/8B (both with a Qwen2 language backbone), Gemma-3-4B/12B-it. [F§1; F§6 "Paper note"]
3. Tasks: reading synthetic clocks (500 behaviour images, 480 describe images), a text-only two-hand prompt (432 keys), image conditions (matching / blank / mismatched clock), styled clocks, real photos, and non-clock two-number tasks (date, coordinates, scoreboard, money, eggs). [F§1, F§12-13, F§21, F§23]
4. Methods: behaviour and describe checks, linear probes, logit lens, activation patching (E2), attention knockout (E1), attention-edge blocking (E3d), role isolation (slot-wise blocking), order flips and order x conversion designs; pre-registered with an append-only deviations log. [F§2-3, F§17, F§21, F§23; PREREG_MECHANISM.md]
5. Current state: in the TEXT clock prompt, small models make "role-binding errors" (full swaps and one-way leaks) that shrink with size, are causally tied to attention from the answer slots, disappear when the hour is named first, and need both the minute-first order and the hand-to-minute conversion (LA1: pre-registered verdict "conversion account", but Qwen-3B and InternVL3-2B still converted in the no-conversion cell, so only Gemma-4B separates the accounts); no comparable errors were found outside the clock; on images most errors are other misreadings. [F§15, F§17, F§21, F§23, F§22]

## 2. Models and settings
| Model | dtype | Notes | Source |
|---|---|---|---|
| Qwen2.5-VL-3B-Instruct | fp16 | Qwen/InternVL stay fp16; repetition penalty forced to 1.0 (checkpoint ships 1.05) | P:2026-11-08 third entry; P:2026-11-06 fourth entry |
| Qwen2.5-VL-7B-Instruct | fp16 | as above | same |
| InternVL3-2B-hf | **fp16 in A, C (probe), D, D2, D3-IVL, D4, E, F1a, R1; bf16 in OG, BAT-1, GE3dN, R3, FIN-1, FIN-3, FIN-4, LA1, LW1, WD1** (see note and table below) | ships no repetition penalty | "Loading ... in" lines in `match_<run>_results/logs/*.log`, `internvl3_2b_results/logs/`, `internvl3_rerun_probe_results/logs/`; P:35th |
| InternVL3-8B-hf | **fp16 in B, C (64-token re-run), D, E; bf16 in R3, BAT-3** | 128-token re-run of text_only_v2 / conversion | "Loading ... in" lines in `match_<run>_results/logs/*.log`, `internvl3_8b_results/logs/`, `internvl3_rerun_probe_results/logs/`; P:35th |
| Gemma-3-4B-it | **bf16** (fp16 overflows; fp32 cross-check exists) | fp16: residual stream 51392 at layer 4, first inf at layer 5 | F§6b; F§7 |
| Gemma-3-12B-it | **bf16**, cap `0:9.5GiB,1:13.5GiB`, 3 module groups offloaded to disk | | F§6c; F§8 |

**Note (recorded in the thirty-fifth deviations entry, 2026-11-28):** the InternVL adapter also reads the env variable `CLOCK_DTYPE` (`adapters.py`, `_internvl_dtype`, default float16). Notebooks that set `CLOCK_DTYPE=bfloat16` globally for Gemma therefore loaded InternVL in bf16 (the log line "Loading OpenGVLab/InternVL3-2B-hf in bfloat16" appears in the runs listed). Notebooks A, B and C have their logs in `internvl3_2b_results/`, `internvl3_8b_results/`, `internvl3_rerun_probe_results/`: all fp16. The headline InternVL behaviour, describe and conversion files in `results/internvl3-2b|8b/` come from these fp16 runs; the bf16 runs feed `results/order_generality/`, `results/battery/`, `results/mech_e3_roleiso/`, `results/*_photos/`, `results/final/`, `results/lookalike/`, `results/lw1/` and `results/wd1/`. Consistent with this (not proven): InternVL3-2B is the only model whose re-run replies are below 100% identical to the earlier fp16 replies (V1 97.0% in FIN-1, 97.5% / 97.7% in GE3dN). [F§17; F§23] Qwen models loaded in float16 in every logged run.

**InternVL dtype, every run that loaded an InternVL model** (read 2026-12-05 from the "Loading OpenGVLab/... in" lines of each run's `logs/*.log`):

| Run | InternVL3-2B | InternVL3-8B | Log folder |
|---|---|---|---|
| A | fp16 | - | `internvl3_2b_results/` |
| B | - | fp16 | `internvl3_8b_results/` |
| C | fp16 | fp16 | `internvl3_rerun_probe_results/` |
| D | fp16 | fp16 | `match_D_results/` |
| D2 (first gate run) | not recorded (no result folder) | - | - |
| D2' | fp16 | - | `match_D2_results/` |
| D3-IVL | fp16 | - | `match_D3IVL_results/` |
| D4 | fp16 | - | `match_D4_results/` |
| E | fp16 | fp16 | `match_E_results/` |
| F1a | fp16 | - | `match_F1a_results/` |
| R1 | fp16 | - | `match_R1_results/` |
| R3 | bf16 | bf16 | `match_R3_results/` |
| GE3dN | bf16 | - | `match_GE3dN_results/` |
| OG | bf16 | - | `match_OG_results/` |
| BAT-1 | bf16 | - | `match_BAT1_results/` |
| BAT-3 | - | bf16 | `match_BAT3_results/` |
| FIN-1 | bf16 | - | `match_FIN1_results/` |
| FIN-3 | bf16 | - | `match_FIN3_results/` |
| FIN-4 | bf16 | - | `match_FIN4_results/` |
| LA1 | bf16 | - | `match_LA1_results/` |
| LW1 | bf16 | - | `match_LW1_results/` |
| WD1 | bf16 | - | `match_WD1_results/` |

- **Decoding:** plain greedy; headline `repetition_penalty = 1.0` for all models; the Qwen rp 1.05 results are the sensitivity set (`*_rp105*`). Exception: the September Qwen2.5-VL probe runs generated their final answers at 1.05 [P:sixty-first]. [F header lines 4; P:2026-11-06 fourth entry; F§4]
- **rp 1.05 sensitivity, flagged differences (Qwen-3B):** wrong-given-both-exact 70.5% vs 55.0%; text-only 64.4 vs 67.6; matching 54.2 vs 61.8; E3e verdict mixed (rp 1.0) vs language-side (rp 1.05); leaks 40 vs 46. Qwen-7B: within 1 point except McNemar p 0.065 vs 0.013 and the E3f word-form verdict. [F§4]
- **Token caps:** text/conversion 32 tokens (Gemma-4B 32-token numbers are primary, 128-token run is a sensitivity) [F§7; F§1 header]; Gemma-12B text/conversion 256 tokens [F§8; P:eighth]; InternVL3-8B text/conversion 128 tokens [P:2026-11-05 post-run]; describe 120 tokens [F§9 G2b; P:29th item 7]; final-round text 32 tokens [P:29th item 2]; block generation (battery_blocks) at most 24 tokens [`results/final/internvl3-2b/battery_blocks_run_config.json`].
- **Parsers:** describe: tolerant parse = PRIMARY for all six models, strict = sensitivity (decided 2026-11-09, before any Gemma describe result) [F§6d; P:sixth]; a markdown-stripping normalisation step is applied to all models (verified a no-op on 54,810 stored replies) [F update log 2026-11-08]; HH:MM via `mech_lib.parse_hhmm`; E3 clock-set selection stays on the strict columns [F§6d].

## 3. Experiments, in order
Format: **name** — notebook — what was tested — prediction — verdict as computed — key numbers [source].

**Early phase (Steps 1-3, Qwen2.5-VL-3B; before the pre-registration and before the rp 1.0 decision, i.e. checkpoint rp 1.05).** `clock_behavior.ipynb`, scripts. Behaviour exact 1.8% (n=500), describe-prompt exact 2.2%; minute hand described right 82% (±1 number, n=480); wrong despite both hands right 66.0% (147 images); text-only conversion 100% on a small hand-checked set; probe R² 0.94 at layer 21, vision encoder R² 0.96; patching: image-token transfer 75.6% (3B) vs 72.0% (7B) on fresh pairs; the cross-model depth claim **failed replication** (diff +3.6%, CI [-7.9, +15.0], p 0.5433). No pre-registered verdicts. [README "Results"] These numbers are superseded by the rp 1.0 headline (e.g. wrong-given-both 70.5%, n=122). [F§1]

**Behaviour (E0)** — notebooks A, B, Q, G1, G2b — exact HH:MM on 500 synthetic clocks — descriptive — exact 1.8 / 12.6 / 8.8 / 9.8 / 0.4 / 2.8% (Qwen-3B / Qwen-7B / InternVL3-2B / InternVL3-8B / Gemma-4B / Gemma-12B). [F§1 row "Image behaviour"]

**Describe (E0)** — same notebooks — describe hands then answer, 480 clocks — descriptive — both hands exactly right 25.4 / 50.6 / 30.0 / 48.8 / 5.6 / 23.1%; final answer wrong given both right 70.5% (n=122) / 0.0% (n=243) / 0.7% (n=144) / 6.8% (n=234) / 63.0% (n=27) / 9.0% (n=111). [F§1]

**Text-only gate / verify gates (notebooks D, D2, D2pp=D2'', D3-IVL, D3-Q)** — gating checks G1-G13 before hook-based parts — gate rules G2-own >= 0.95, G8b >= 0.95 — first run CRASHED (cross-device error in G4; G2 failed for Qwen-3B 0.85 and InternVL3-2B 0.83) [P:2026-11-05 post-run]; after the fp32 eager fix InternVL3-2B passed, Qwen failed G8b (0.72 / 0.94) because of the checkpoint repetition penalty [P:2026-11-06 third entry]; at rp 1.0 all gates pass (Qwen-3B G2-own 0.97, G8b 1.0; Qwen-7B 1.0 / 1.0; InternVL3-2B G2-own 0.95). [P:2026-11-07 post-run; F§3 "Gates"]

**Conversion test (text-only and image conditions)** — notebooks A/B/Q/G1/G2a — minute accuracy in text-only vs matching / blank / mismatched clock (432 keys) — descriptive (McNemar) — see table 4b. [F§1]

**Text-light pilot** — notebook D4 / Q — hour in text, minute only from the image; E2 floor >= 0.15 — Qwen-3B **0.093 (fails)**, Qwen-7B 0.637, InternVL3-2B 0.500, InternVL3-8B 0.750; Gemma not run. [F§1 row "Text-light pilot"] (rp 1.05 value for Qwen-3B 0.109 [P:2026-11-06 third entry item 4].)

**Probes** — README Step 2 (Qwen-3B), G1 (Gemma-4B) — linear decodability of the minute hand — descriptive — Gemma-4B 12-way 88.5% (last token, layer 15), 96.7% (mean-pooled image tokens), 95.0% (vision encoder), while 4.0% of its final answers have the right minute; Qwen-3B 95.2% last token (layer 21) with the same script. [F§7 "Probe"] Notebook C (`notebook_C_rerun_probe.ipynb`, InternVL3) exists, but its results are NOT summarised in FINDINGS.md; not verified here.

**E3a logit lens** — D3-IVL, D3-Q — gold-minus-leak log-odds — descriptive — InternVL3-2B final layer: right +5.8, leak-error -2.7; Qwen-3B: right +6.9, leak-error +2.0. [F§3]

**E3b N-span patching** — Qwen-3B: SUPPORTED at 11/12 layers (shift up to +12.3 nats, layer 21), H-span 0/12; InternVL3-2B: SUPPORTED (+11 to +13 nats at 8/9 layers). Statement about the N token, not about the leak. [F§2]

**E3c restoration** — Qwen-3B: SUPPORTED (single cell: layer 21, hour token, 52.8% vs best control 16.7%); InternVL3-2B: NOT SUPPORTED (best 48.8% vs control 23.8%, bar 50%; exploratory). [F§2]

**E3d edge knockout (block answer -> hour token, all layers)** — D3-IVL, D3-Q, GE3d run 2 — the key causal test of M-bind — rule: leaks drop >= 30%, minute accuracy +4 points with CI excluding 0, random-span control within 2 points — 
- Qwen-3B: **SUPPORTED** — leaks 40 -> 13 (-67.5%), accuracy +9.3 [+5.8, +13.0], random-span -0.9. [F§2; F§11]
- InternVL3-2B: **NOT SUPPORTED** — leaks 117 -> 28 (-76.1%), accuracy +22.5 [+17.4, +27.5], random-span **+3.0** (> 2). [F§2; F§11]
- Gemma-4B (exploratory, outside the Holm family): **SUPPORTED** — leaks 131 -> 25 (-80.9%), +21.3 [+16.0, +26.6] all keys, +24.0 [+18.1, +29.8] on 384 parsed keys, random-span -1.4. [F§11]
- Qwen-7B (specificity control): not supported — leaks 6 -> 2, +1.4 [+0.5, +2.5]. [F§2]
- **Holm over {3B, 2B, 7B}:** adjusted p (accuracy) 0.0003 / 0.0003 / 0.031; (leaks) 0.0003 / 0.0003 / 0.12; no verdict changes. [F§2; `results/mech_e3/e3d_family_holm.csv`]
- Reading rule: the gain is MINUTE-slot accuracy; whole-time gains +3.2 (274 -> 288 of 432 keys correct; corrected 2026-11-28, was "+3.3") / +14.6 / -0.2 points (Qwen-3B / InternVL3-2B / Gemma-4B; Gemma-4B 118 -> 117 of 432 keys correct, -0.3 on the 384 parsed keys; all three from the E3d runs D3-Q, D3-IVL (fp16) and GE3d run 2 (bf16), all 432 keys). [F§2 reading rule; F§15; `results/mech_e3/e3d_error_split_report.txt` section C; P:34th; P:43rd]

**E3e description transplant** — Qwen-3B verbatim, rp 1.0: 122 clocks; wrong without image 57.4%, with image 70.5%; diff -13.1 [-23.8, -3.3] (over clocks; clustered over (N, H) about [-33, +7]; P:sixty-first) → **MIXED**; rp 1.05 sensitivity (111 clocks): -0.9 [-10.8, +9.0] → language-side. Other models descriptive: InternVL3-2B 66.7% vs 0.7%, Qwen-7B 0.8% vs 0.0%, InternVL3-8B 13.4% vs 7.4%. [F§2; F§3]

**E3f hour-12 anomaly** — numeral -> word form: Qwen-7B gap 21.6 -> 7.7 points → numeral/tokenisation-form rule SUPPORTED at rp 1.0 (not at rp 1.05: 19.6 -> 13.2); Qwen-3B 33.0 -> 37.6 and InternVL3-2B 40.0 -> 23.4: the gap stays. [F§3]

**E1 attention knockout (image evidence by layer)** — notebook E — InternVL3-2B machinery check **INVALID** (blocked-all vs text-only gaps 6.7 / 12.5 points, both > 5) → all 2B E1 results exploratory; H-E1-1 not supported (best window w16-20 drop 10.6 points = 48% of T=22.0), H-E1-2 not supported (54 -> 36), H-E1-3 within 3 points (-1.2); Qwen-7B and InternVL3-8B: verify gate G5 FAILED, no cells ran → **not evaluated**. Qwen-3B (machinery valid; exploratory): image lowers accuracy (54.2% vs 64.4%), blocking layers 16-20 / 24-28 raises it 6.7 / 5.8 points. [F§2; F§3]

**E2 cross-clock image-token patching** — F1a (InternVL3-2B, 100 pairs, gates V1-V4 pass) — standard prompt: the "minute-hand region" rule NOT supported (+10 points, Holm p 0.04 at layers 0 and 14, but not above other regions: +1 to +4, CIs include 0); cue/consistency rule NOT supported; text-light variant (positive control): all-token +34-36 points, minute-hand tokens +19-21 points at layers 0-17 (Holm p 0.006). F1b (Qwen-7B) and F2 (InternVL3-8B): **built, not run**; Qwen-3B dropped from E2. [F§5a; F§5 status]

**Gemma onboarding G0 / G0b / G0c / G1 / G1b / G2a / G2b** — G0 fp16 FAIL (non-finite logits) [F§6]; G0b: 4B bf16 and fp32 PASS, 12B bf16 OOM [F§6b]; G0c: 12B bf16 PASS at the first cap [F§6c]; G1 (4B pipeline) done; G1b (128 tokens) pre-registered success rule **NOT MET** (6 cap hits vs rule <= 5 and 0) → 32-token numbers stay primary [F§7]; G2a (12B, 256 tokens) cap rule met (0 hits) [F§8]; G2b (12B describe + behaviour) done [F§9].

**Role isolation (E3d-mirror)** — GE3dN — cells intact / H_all / mirror / both / random_mirror / random_both — R-1 swaps in `both` <= 50% of intact AND mirror hour-slot +4 points; R-2 `both` whole-time >= +4 and above H_all; R-3 random controls within 2 points / 15% swaps; R-4 >= 95% keep a correct hour slot — **Qwen-3B SUPPORTED, InternVL3-2B SUPPORTED, Gemma-4B NOT SUPPORTED (R-3 fails: random -5.5 and -6.5 points)**; swaps 34 -> 1, 42 -> 0, 118 -> 3; `both` whole-time +10.6 [+6.5, +14.8], +21.1 [+16.0, +26.4], +22.7 [+17.8, +27.8] (denominators 432 / 432 / 384 parsed keys). Validity V1-V3 and G14 pass. [F§17; P:21st]

**Reverse control (block the minute-number token, N_all)** — Qwen-3B: leaks 40 -> 144, accuracy -53.5 [-60.0, -46.8]; InternVL3-2B: 117 -> 270, -42.6 [-48.4, -37.0] (descriptive, from the `full` E3d runs); Gemma-4B (GE3dN): **NOT INTERPRETABLE** (validity V2 failed: 39.8% of keys changed, bar 50%; not amended). [F§14; F§17; F§18]
Intervals: 95% percentile cluster bootstrap over the 144 (N, H) cells with numeric cluster labels, 10,000 resamples, seed 0 (the `mech_e3._summarize_d` method); values replaced 2026-12-05, point estimates unchanged.

**Styles R1 / R2 and photos R3 (P1-P6)** — notebooks R1, R2, R3 — [F§12; F§13]
| | Prediction | Verdict | Key numbers |
|---|---|---|---|
| P1 | styled exact <= 20% in all 7 cells | **supported** | 0.2-5.4% |
| P2 | image-effect sign unchanged in 6 cells (Holm) | **supported** | all signs match; Holm p 4e-9 ... 0.04 |
| P3 | Gemma-4B styled matching within 5 points of blank | **not supported** | S2 +9.0 [+3.7, +14.3] over keys; clustered over (N, H) [+2.5, +15.3] (P:sixty-first) |
| P4 (exploratory) | Qwen-7B ticks-only describe minute <= 74.4% | supported | 84.4% -> 19.2% |
| P5 | styled leaks >= 70% of standard in 6 cells | **not supported** | Gemma-4B S2 45 vs bar 54 |
| P6 | photo exact <= 10% all 5 models AND photo hour >= 25% for Qwen-7B, InternVL3-8B | **not supported** | exact 0.4-3.6% (holds); hour 17.6% and 16.0% (fails) |

**Error split (swaps vs leaks)** — CPU, `analysis/error_split.py` — descriptive — text-only (432): full swaps / one-way leaks: Qwen-3B 34 / 6, Qwen-7B 4 / 0, InternVL3-2B 44 / 70, InternVL3-8B 0 / 2, Gemma-4B 118 / 13, Gemma-12B 15 / 1. [F§14; `results/mechanism_E0/error_split.csv`]

**Order and generality (OG)** — `notebook_OG_order_and_generality.ipynb` — flip the clock prompt to hour-first; date task — role-binding reading (errors stay within 30%) vs recency reading (drop > 50%); date: small models swap more than Qwen-7B — **recency reading for all three scored small models** (swaps 34 -> 6, 44 -> 0, 118 -> 6; whole-time +21.3, +24.1, +21.8 points); date prediction **NOT supported** (0, 10, 0 swaps of 648 vs 1). The drop cannot distinguish recency from positional copying (written in advance). [F§21; P:28th]

**Role-binding battery (BAT-1 to BAT-6)** — date, coordinates, scoreboard, both orders, images, probe, blocks — P-1 small models swap more than Qwen-7B; P-2 size; P-3 order; P-4 image; P-5 blocks — **P-1 not evaluable (floor) for all three tasks**; P-2 and P-4 no scorable cell; P-3 no order effect >= 5 points; **P-5 not evaluable** (no qualifying cell; BAT-5/6 QUALIFY empty, not run); battery verdict: "role errors were found only in clock-like tasks; nothing more is claimed". Swaps + leaks per task 0-1 (Qwen-3B, Gemma-4B), 0-11 (InternVL3-2B). Two cells not interpretable (InternVL3-2B date matching image slot2_first; InternVL3-2B date probe; parse < 90%). [F§21; P:28th; `results/battery/battery_report.txt`]

**Final round (FIN-1 to FIN-3, part 5)** — [F§23; F§22; P:29th-31st; `results/final/final_round_report.txt`]
- **F1** (clock order x conversion, C' primary): **conversion x order interaction in all three small models** (secondary C/D: same). RB A / B / C' / D': Qwen-3B 42 / 6 / 6 / 0; InternVL3-2B 117 / 10 / 21 / 2; Gemma-4B 143 / 14 / 4 / 0.
  - Design note (post hoc, see F§25): in A/B the minute is stated as 'the number N' (same phrase as the hour clause, values 1-12, conversion needed); in C'/D'/E/F it is 'minute M'. The 'conversion' factor therefore changes together with wording (and, for C'/D', value range). LA1 rules out look-alike values alone; it does not separate conversion from wording.
- **F2** (money x5, eggs x12, 2 x 2): **not supported** for either task; only 1 of 3 small models per task has data (task smoke gates skipped 5 of 8 model x task runs). InternVL3-2B money: RC 27, RN 48 (reordering alone suffices).
- **D-1** (hour-first describe lowers role errors > 50%): **not supported** in any model (42 -> 65, 72 -> 64, 32 -> 44; Gemma corrected from 30 -> 34, P:sixty-first).
- **D-2** (wrong-given-both >= 10 points lower): Qwen-3B **supported** (70.5% -> 52.1%, but on 122 -> 48 clocks); InternVL3-2B not supported (0.7% -> 8.5%); Gemma-4B **not scored** (17 both-right clocks).
- **Part 5** (offline, descriptive): image swaps + leaks are 6-17% of behaviour errors and 4-40% of describe errors, above chance. [F§22; P:30th; `results/mechanism_E0/image_role_errors_report.txt`]

**FIN-4 (blocks on InternVL3-2B money)** — gate PASS; B2-B4 pass; **B1 FAILED (85.4% < 90%) → NOT INTERPRETABLE**, no R-1..R-4 verdict. Recorded numbers: swaps intact 15 -> both 0; slot-1 69.4% -> 96.5%; whole-answer 5.6% -> 9.0%. [F§24; P:33rd; `results/final/final_blocks_report.txt`]

**Mechanism inventory and control-adjusted contrasts (post hoc, exploratory; F§26)** — all interventions act on all heads. Layer localisation of the role-binding effect exists only from the E3d 4-layer windows: Qwen-3B window 24-28 (leaks 40 -> 16), InternVL3-2B window 20-24 (117 -> 37); no window-level random control; Gemma-4B, Qwen-7B, role isolation, reverse control: all layers only. **No head-wise localisation** (the only head analysis, early-phase `qwen_prior/heads.py`, is about image read-out: 16 heads, 0 significant). Block minus random span, same keys, key bootstrap: E3d minute +10.2 [+7.2, +13.2] / +19.4 [+15.0, +23.8] / +22.7 [+18.1, +27.3] (Qwen-3B / InternVL3-2B / Gemma-4B), swaps -28 / -39 / -105; role isolation both - random_both minute +13.0 / +20.8 / +34.3, swaps -37 / -41 / -99; verdicts unchanged. InternVL3-2B random control: 432 per-key draws (positions not stored), +3.0 [+1.2, +5.1] points, 16 keys gained / 3 lost. [F§26; P:38th; `results/mech_e3/posthoc_control_adjusted.txt`]

**Look-alike test (LA1)** — `kaggle/notebook_LA1_lookalike.ipynb` — cells E (minute first, minute 1-12, no conversion) and F (hour first), 432 keys, M = H keys (36) excluded — look-alike account if RB(E) >= 50% of RB(A) in >= 2 of 3 small models; conversion account if <= 30% — **CONVERSION ACCOUNT** (as computed): RB(E) / RB(A) Qwen-3B 10 / 42 = 24%, InternVL3-2B 51 / 117 = 44% (between), Gemma-4B 23 / 143 = 16%; RB(F) 3 / 7 / 0; Qwen-7B 0 / 0. Run health OK, smoke gates 5/5, parse >= 87.7%; dtype Qwen fp16, InternVL3-2B bf16, Gemma-4B bf16. **Caveat (descriptive, added after the data):** in E the models multiplied the given minute by 5 anyway in 305 (Qwen-3B), 257 (InternVL3-2B), 45 (Gemma-4B) of 396 scored keys, so E removed the arithmetic only for Gemma-4B. [F§25; P:32nd; P:36th; `results/lookalike/lookalike_report.txt`]
**LW1 (layer-window localisation on held-out prompts)** — `kaggle/notebook_LW1_layer_windows.ipynb` — cell-A wording with 3 new lead-ins (432 held-out keys); E3d-style H-span block in one 4-layer window vs all layers vs the same number of random question tokens in the window; windows Qwen-3B [24,28) and InternVL3-2B [20,24) fixed from E3d, Gemma-4B found by a discovery sweep on the original prompts ([20,24), RB 34 vs 125-145 in the other 8 windows; rule applied by the code before confirmation) — supported if (a) the window removes >= 50% of the all-layer RB reduction, (b) minute H_win - rand_win CI lower bound > 0, (c) |rand_win - intact| <= 2.0 points — **3 of 3 supported → "the window localisation replicates on held-out prompts"**: RB intact / H_all / H_win / rand_win Qwen-3B 49 / 18 / 16 / 49, InternVL3-2B 110 / 33 / 43 / 109, Gemma-4B 170 / 26 / 29 / 171; window share 106% / 87% / 98%; (b) +5.3 [+2.8, +7.9] / +15.3 [+11.3, +19.4] / +26.9 [+22.0, +31.7]; (c) -0.2 / -0.5 / +0.2. Run health OK (3.03 h; build guess ~3.9 h), G15 and smoke gates pass, parse 100%; dtype Qwen fp16, InternVL3-2B bf16, Gemma-4B bf16. [F§27; P:39th; P:41st; `results/lw1/lw1_report.txt`]
**WD1 (shared-wording test)** — `kaggle/notebook_WD1_shared_wording.ipynb` — A'' = cell A with the hour clause "the number H" -> "hour H" (minute clause, conversion and minute-first order kept); B'' = hour-first order control; 432 keys; RB(A) from the stored FIN cell A — shared-wording account if RB(A'') <= 30% of RB(A) in >= 2 of 3 small models, not-wording if >= 50% — **NOT-WORDING ACCOUNT** (as computed): RB(A'') / RB(A) Qwen-3B 23 / 42 = 55%, InternVL3-2B 85 / 117 = 73%, Gemma-4B 59 / 143 = 41% (between); RB(B'') 1 / 6 / 12; Qwen-7B 5 vs 6, B'' 0. Full swaps A -> A'': 35 -> 16, 44 -> 10, 129 -> 46. Run health OK (0.64 h), smoke gates pass, parse >= 92.1%; dtype Qwen fp16, InternVL3-2B bf16, Gemma-4B bf16 (= FIN-1 / FIN-2). [F§28; P:40th; P:42nd; `results/wd1/wd1_report.txt`]
- Design note (post hoc, see F§25): in A/B the minute is stated as 'the number N' (same phrase as the hour clause, values 1-12, conversion needed); in C'/D'/E/F it is 'minute M'. The 'conversion' factor therefore changes together with wording (and, for C'/D', value range). LA1 rules out look-alike values alone; it does not separate conversion from wording.

## 4. Headline tables

### 4a. Text-only accuracy and role errors (432 keys) [F§1; F§14; `results/final/final_round_report.txt` for whole-time]
Runs: `results/<model>/conversion_test.csv`, condition text_only (InternVL fp16, Gemma bf16, Qwen fp16 rp 1.0); the cell-A whole-time row is from FIN-1 / FIN-2 (InternVL3-2B bf16).
| | Qwen-3B | Qwen-7B | InternVL3-2B | InternVL3-8B | Gemma-4B | Gemma-12B |
|---|---|---|---|---|---|---|
| Minute accuracy, text only | 64.4% | 97.9% | 49.8% | 97.9% | 32.4% (39.4% at 128 tok) | 92.4% |
| Whole-time, cell A (FIN-1/2 re-run) | 63.4% | 96.5% | 49.1% | not run | 27.5% | not run |
| Role-binding errors (minute = Hx5) | 40 | 6 | 117 | 2 | 132 | 16 |
| Full swaps / one-way leaks | 34 / 6 | 4 / 0 | 44 / 70 | 0 / 2 | 118 / 13 | 15 / 1 |

Definitions: swaps / one-way leaks follow `analysis/error_split.py` (full swap = hour slot = N mod 12 AND minute = (H mod 12) x 5, keys with N != H; one-way leak = hour slot = H AND minute = (H mod 12) x 5). "Role-binding errors" is the pre-registered `leak` label (minute = (H mod 12) x 5, not correct, hour slot not checked); it also counts minute = Hx5 with another hour slot: 0 / 2 / 3 / 0 / 1 / 0. So swaps + leaks (40 / 4 / 114 / 2 / 131 / 16) can be lower than the label count. [`results/mechanism_E0/error_split.csv`]

### 4b. Image effect on the minute (conversion test, 432 keys) [F§1]
| | Qwen-3B | Qwen-7B | InternVL3-2B | InternVL3-8B | Gemma-4B | Gemma-12B |
|---|---|---|---|---|---|---|
| Text only | 64.4% | 97.9% | 49.8% | 97.9% | 32.4% | 92.4% |
| Matching clock | 54.2% | 99.5% | 71.8% | 100.0% | 46.1% | 88.7% |
| Blank image | 66.2% | 100.0% | 45.6% | 98.8% | 47.9% | 81.9% |
| Mismatched: follows text / image | 56.0 / 3.9% | 100 / 0.0% | 43.8 / 15.3% | 96.3 / 2.5% | 44.9 / 6.0% | 83.6 / 3.0% |
| McNemar text vs matching | p=4.6e-5 (hurts) | p=0.065 | p=3e-15 (helps) | p=0.004 | p=1.8e-6 (helps) | p=0.048 (hurts) |

### 4c. Order x conversion, role-binding errors RB (432 keys; ambiguous keys excluded) [`results/final/final_round_report.txt`; F§23; E/F: `results/lookalike/lookalike_report.txt`, F§25]
RB here = minute slot (H mod 12) x 5 OR H (hour copied), not the truth; 42 ambiguous keys excluded (N = H mod 12, or H = the given minute). So cell A differs from the 4a counts by definition: Qwen-3B 40 (x5) + 2 (copy) = 42; InternVL3-2B 116 + 1 = 117; Gemma-4B 129 + 14 = 143. Runs: FIN-1 (Qwen-3B fp16, InternVL3-2B **bf16**, Qwen-7B fp16), FIN-2 (Gemma-4B bf16); the cell-A replies equal the 4a text-only replies for 100% (Qwen-3B, Gemma-4B) and 97.0% (InternVL3-2B) of the keys.
| Cell | Qwen-3B | InternVL3-2B | Gemma-4B | Qwen-7B (ref.) |
|---|---|---|---|---|
| A minute first, conversion | 42 | 117 | 143 | 6 |
| B hour first, conversion | 6 | 10 | 14 | 0 |
| C' minute first, no conversion (parallel wording, primary) | 6 | 21 | 4 | 0 |
| D' hour first, no conversion | 0 | 2 | 0 | 0 |
| C minute first, no conversion (minimal wording) | 5 | 5 | 9 | 1 |
| D hour first, minimal wording | 1 | 1 | 2 | 0 |
| E minute first, look-alike minute 1-12 (LA1; M = H keys excluded, 396 scored) | 10 (24% of A) | 51 (44% of A) | 23 (16% of A) | 0 |
| F hour first, look-alike (LA1; 396 scored) | 3 | 7 | 0 | 0 |
| E: answers with minute = 5 x M (converted anyway; descriptive) | 305 | 257 | 45 | 142 |
| Minute = 5 x given number (post hoc; F§25 note): A / B converted as asked (minute right), of 390 | 260 / 356 | 202 / 315 | 117 / 206 | 382 / 390 |
| C' / D' converted anyway, of 60 testable keys (M = 5 or 10) | 29 / 22 | 33 / 31 | 4 / 2 | 6 / 5 |
| E / F converted anyway, strict (valid minute <= 59), of 363 testable keys | 274 / 234 | 234 / 203 | 44 / 36 | 109 / 144 |

E/F use their own pre-registered exclusion (M = H, 36 keys); with cell A's 42 keys RB(E) is 6 / 46 / 23 / 0. The E row "305 / 257 / 45 / 142" counts minute = 5M mod 60 over 396 keys (it includes M = 12 -> "00"); the strict row uses only keys where 5M is a valid minute. Wording: A/B say "the number N", C'/D'/E/F say "minute M", so A vs C' changes wording, value range and conversion together (F§25 note). LA1 run: Qwen fp16, InternVL3-2B bf16, Gemma-4B bf16 (same dtypes as FIN-1 / FIN-2).

### 4d. E3d blocking (432 keys, all keys) [F§11; F§15]
Runs: D3-Q (Qwen-3B fp16), D3-IVL (InternVL3-2B fp16), GE3d run 2 (Gemma-4B bf16). Leaks = the pre-registered `leak` label. Gemma-4B intact leaks are 131 here vs 132 in 4a: the E3d intact cell is regenerated by `mech_e3.py`; one key (lead 2, N 2, H 3) is "03:15" in the conversion test and "03:10" in E3d.
| | Qwen-3B | InternVL3-2B | Gemma-4B |
|---|---|---|---|
| Leaks intact -> hour block (random) | 40 -> 13 (44) | 117 -> 28 (113) | 131 -> 25 (137) |
| Minute-slot accuracy gain [CI] | +9.3 [+5.8, +13.0] | +22.5 [+17.4, +27.5] | +21.3 [+16.0, +26.6] |
| Random-span change | -0.9 | +3.0 | -1.4 |
| Whole-time intact -> hour block -> random | 63.4 -> 66.7 -> 62.5% | 49.1 -> 63.7 -> 52.1% | 27.3 -> 27.1 -> 26.2% |
| Pre-registered verdict | supported | not supported | supported (exploratory) |

### 4e. Role isolation, whole-time accuracy [F§17]
Denominators: Qwen-3B 432 keys, InternVL3-2B 432 keys, Gemma-4B **384 parsed keys** (of 432). Run: GE3dN (Qwen-3B fp16, **InternVL3-2B bf16**, Gemma-4B bf16). InternVL3-2B intact therefore differs from the fp16 E3d / E0 runs: whole-time 50.2 vs 49.1%, minute 50.9 vs 49.8%, swaps 42 vs 44, leak label 115 vs 117. Gemma-4B intact and H_all replies equal GE3d run 2 (V1 100%): 30.7 -> 30.5 here is the same one key (118 -> 117) as 27.3 -> 27.1 on all 432 keys in 4d.
| | intact | H_all | mirror | both | random_mirror | random_both | verdict |
|---|---|---|---|---|---|---|---|
| Qwen-3B | 63.4 | 66.7 | 70.1 | 74.1 | 62.3 | 62.3 | supported |
| InternVL3-2B | 50.2 | 64.1 | 53.0 | 71.3 | 48.6 | 50.7 | supported |
| Gemma-4B | 30.7 | 30.5 | 46.9 | 53.4 | 25.3 | 24.2 | not supported (R-3) |

### 4f. LW1, held-out prompts (432 keys; RB over 390 scored keys; minute % over 432) [F§27; `results/lw1/lw1_report.txt`]
Run LW1: Qwen-3B fp16, InternVL3-2B bf16, Gemma-4B bf16. Windows 0-based, half-open.
| | Qwen-3B [24,28) of 36 | InternVL3-2B [20,24) of 28 | Gemma-4B [20,24) of 34 |
|---|---|---|---|
| RB intact / H_all / H_win / rand_win | 49 / 18 / 16 / 49 | 110 / 33 / 43 / 109 | 170 / 26 / 29 / 171 |
| Minute % intact / H_all / H_win / rand_win | 64.4 / 71.5 / 69.4 / 64.1 | 51.6 / 68.8 / 66.4 / 51.2 | 34.3 / 65.3 / 61.3 / 34.5 |
| Whole-time % intact / H_win | 63.4 / 66.0 | 49.5 / 62.7 | 31.5 / 32.2 |
| Window share of all-layer RB reduction | 106% | 87% | 98% |
| Minute H_win - rand_win [95% CI] | +5.3 [+2.8, +7.9] | +15.3 [+11.3, +19.4] | +26.9 [+22.0, +31.7] |
| Verdict | supported | supported | supported |

Held-out intact RB vs original E3d intact (same F1 definition): 49 vs 42, 110 vs 117, 170 vs 141.

### 4g. Exploratory follow-up tests SO3-SO7 (2026-12-29) [P:sixtieth; F§33]
| Test (entry) | Verdict by the rule | Key numbers (Qwen / InternVL3 / Gemma unless said) |
|---|---|---|
| SO3 recency (55th): a room number K is mentioned after or before the cell A sentence | **MIXED**: extra sentence changes the behaviour / role account / not interpretable (K_end parsed 69.4%). No model supports the recency account | H-errors A, K_end, K_start: 42, 53, 15 / 117, 115, 79 / 143, 108, 85; K-errors in K_end 5 / 2 / 3, in A (chance) 4 / 2 / 6 |
| SO4 attention block on the text-only LM (56th) | **Qwen2.5-3B-Instruct: supported for both rules; Qwen2.5-3B base: not supported for both** | Instruct role errors 117 -> 22 (all layers), 28 (window), 119 (random); base 108 -> 26, 56, 106; base leaks 25 -> 22 |
| SO5 paraphrases (57th) | **Not shown to be robust to wording** (Qwen not robust, InternVL3 not robust, Gemma robust) | minute-first role errors of 130, A / P1 / P2 / P3 / P4: 26, 4, 1, 7, 29 / 74, 31, 13, 15, 66 / 77, 46, 28, 39, 83 |
| SO6 ten random draws per key (58th) | Control criterion **met in 5 of 6 model and part pairs, not met for InternVL3-2B all layers (+3.22 points)**; 0 of 60 draws reach the real block. The confirmatory verdict of InternVL3-2B is unchanged | role errors, mean of ten draws vs intact and real, all layers: 42.6 vs 42, 13 / 111.8 vs 117, 28 / 140.9 vs 141, 26 |
| SO7 wording (59th) | **"Number phrase" account not shown (0 of 3 models)** | minute-first role errors A, W2, P1N: 26, 29, 4 / 74, 72, 43 / 77, 74, 47 |

**DESCRIPTIVE, post hoc, no rule** (Qwen / InternVL3 / Gemma):
- SO3: in K_end the hour slot holds the room number in 8 / 32 / 6 replies (cell A: 1 / 0 / 1), counting the hour as written; InternVL3 has 34 if 15 and 17 count as 3 and 5.
- SO7: without "long" / "short" (W1) minute-first role errors are 4 / 36 / 28 (A: 26 / 74 / 77); W3 and P1N differ only in "long" / "short" and a comma: 26 / 70 / 69 against 4 / 43 / 47.
- SO5 and SO7: hour first gives fewer role errors than minute first in every wording and model.
- Cell A role errors by lead-in (none / second / third): 26, 10, 6 / 74, 13, 30 / 77, 28, 38 (Gemma parsed only 96 of 144 under the second).
- SO4 base model: role errors 108 -> 26 under the block, but correct minutes only 104 -> 112 of 432.

## 5. Failed or not interpretable (with reason)
- Notebook D first run: verify gate crashed (cross-device tensor error in G4); G2 failed for Qwen-3B (0.85) and InternVL3-2B (0.83). [P:2026-11-05 post-run]
- Qwen gates at rp 1.05: G8b 0.72 / 0.94 (penalty applied only by `generate`); fixed by rp 1.0. [P:2026-11-06 third entry; P:2026-11-07 post-run]
- E1 InternVL3-2B machinery check INVALID (gaps 6.7 / 12.5 > 5) → exploratory only; E1 Qwen-7B / InternVL3-8B gate G5 failed → not evaluated. [F§2]
- E2 F1b (Qwen-7B) and F2 (InternVL3-8B): built, not run. Qwen-3B text-light pilot 0.093 < 0.15 floor → dropped from E2. [F§5; F§1]
- Gemma G0 (fp16): non-finite logits for both models. G0b: 12B bf16 OOM in the vision tower. [F§6; F§6b]
- G1b: 128-token success rule not met → sensitivity only. [F§7]
- GE3d run 1: gates G8 / G8b / G9 failed (prose replies without ':'); gates amended pre-run (fourteenth entry); run 2 passed. [F§9; P:14th; F§11]
- E3d InternVL3-2B: not supported (random-span control +3.0 > 2). E3c InternVL3-2B: not supported (48.8% < 50%). E3e Qwen-3B: mixed. [F§2]
- Gemma-4B reverse control: V2 failed (39.8% < 50%) → not interpretable; V2 not amended. [F§17; F§18]
- Role isolation Gemma-4B: not supported (R-3: random controls -5.5 / -6.5 points). [F§17]
- R: P3, P5, P6 not supported. [F§13]
- OG date prediction not supported. Battery: P-1 not evaluable (floor), P-2 / P-4 no scorable cell, P-5 not evaluable; two InternVL3-2B date cells not interpretable (parse < 90%). [F§21]
- FIN-1/2: task smoke gates failed and skipped 5 of 8 model x task runs (Qwen-3B money + eggs, InternVL3-2B eggs, Gemma-4B money, Qwen-7B money); the gate saved counts only. Gemma-4B eggs IC parse 74.0% → not interpretable. F2 not supported. D-1 not supported; D-2 Gemma-4B not scored. [F§23; P:31st]
- FIN-4: B1 failed (85.4% < 90%; two different generation code paths) → not interpretable. [F§24; P:33rd]
- Early phase: the cross-model depth claim (7B keeps the minute later than 3B) failed replication. [README]

## 6. Open questions and known limitations
- **Conversion vs look-alike numbers:** LA1's pre-registered verdict is "conversion account" (RB(E) 24% / 44% / 16% of A), but Qwen-3B and InternVL3-2B still multiplied the given minute by 5 in most E answers, so for them E changed the wording ("the number N" -> "minute M") rather than removing the arithmetic; only Gemma-4B separates the two accounts (conversion side). WD1 tested the shared wording from the hour side: removing "the number" from the hour clause leaves 55% / 73% / 41% of the role errors (not-wording account as pre-registered); the minute clause still says "the number N", so a change of the minute wording alone (with conversion) is still untested. [F§25; P:36th; F§28; P:42nd]
- **Recency vs positional copying:** the order-flip drop cannot tell them apart (written in advance). [F§21]
- **Generality:** no role errors were found outside the clock prompt (battery; money/eggs mostly not evaluable); the section-18 framing is "not supported as a general claim"; the wording is the owner's decision. [F§21; F§23]
  - Per-test features, prompts and numbers: `docs/generality_table.md`. No non-clock test combined (a) target first, (b) a shared role-free phrase and (c) a conversion; money / eggs RC had (a) + (c) only.
- **E3d repairs only the minute slot:** whole-time gains are +3.2 (274 -> 288 of 432 keys correct; corrected 2026-11-28, was "+3.3") / +14.6 / -0.2 points (Gemma-4B one key, 118 -> 117 of 432). [F§15; P:34th; P:43rd]
- **Size:** one size step per family; descriptive comparison, not a test of a size effect. [F§10]
- **Images:** most image errors are not role errors (part 5); real photos are near chance for every model. [F§22; F§13]
- **Gemma random controls** are not neutral for the hour-slot rows (they damage answers). [F§17]
- **InternVL dtype mix:** the InternVL3-2B/8B results come from fp16 runs (D-series, E, F1a, R1) and bf16 runs (OG, BAT, GE3dN, R3, FIN, LA1, LW1, WD1); the size of the effect on the numbers was not measured. [section 2 note]
- **Block code vs generate path:** `battery_blocks.slot_generate` and `adapter.generate_answer` disagree on 15% of InternVL3-2B money keys. [P:33rd]
- **Photo licence caveat** (per-row label vs image licence) is unresolved; photos are evaluation-only and never redistributed. [F§5 status item 5; P:ninth]
- **Localisation:** layer-wise only, at 4-layer resolution and on all heads: Qwen-3B layers 24-27 of 36, InternVL3-2B 20-23 of 28, Gemma-4B 20-23 of 34; replicated on held-out lead-ins with a window-level random control (LW1, 3 of 3 supported); the held-out prompts change only the lead-in, not the hand clauses; the InternVL3-2B window was found in fp16 (E3d) and confirmed in bf16 (LW1). No head-wise localisation of the role-binding effect. [F§26; F§27]
- **Novelty report:** only the existence, title, authors, date and venue line of its sources were checked, not the findings it quotes. [F§18]

## 7. Deviations log (`PREREG_MECHANISM.md`, in file order; label as written in the file)
| # | Date | Label in file | One-line summary | Pre/post-run |
|---|---|---|---|---|
| 1 | 2026-11-05 | (unnumbered) | implementation choices for notebook D | pre-run |
| 2 | 2026-11-05 | (unnumbered) | notebook D gate crash; no mechanism result | post-run |
| 3 | 2026-11-06 | (unnumbered) | changes after the gate crash | pre-run |
| 4 | 2026-11-06 | second entry | re-check D2' and D4 | pre-run |
| 5 | 2026-11-06 | third entry | D2'/D4 results; Qwen gate fails; repetition-penalty diagnosis | post-run (and pre-run for next check) |
| 6 | 2026-11-06 | fourth entry | DECISION: headline greedy, rp 1.0 for all models | pre-run |
| 7 | 2026-11-07 | (unnumbered) | D2'', Q, D3-IVL results; gates pass at rp 1.0 | post-run |
| 8 | 2026-11-07 | second entry | owner decision (no rule changed) | decision |
| 9 | 2026-11-07 | third entry | E1 and E2 decisions | pre-run |
| 10 | 2026-11-07 | fourth entry | E1/E2 implementation choices | pre-run |
| 11 | 2026-11-08 | (unnumbered) | D3-Q and notebook E (E1) results | post-run |
| 12 | 2026-11-08 | second entry | E2 and E1 follow-up scope | pre-run |
| 13 | 2026-11-08 | third entry | Gemma precision test G0b (bf16 / fp32) | pre-run |
| 14 | 2026-11-08 | (unnumbered) | F1a (E2) and G0b results | post-run |
| 15 | 2026-11-08 | fourth entry | G0c and G1 decisions | pre-run |
| 16 | 2026-11-09 | (unnumbered) | G0c result | post-run |
| 17 | 2026-11-09 | fifth entry | G2a/G2b and describe parser | pre-run |
| 18 | 2026-11-09 | sixth entry | tolerant describe parse = primary | pre-run |
| 19 | 2026-11-09 | (unnumbered) | G1 (Gemma-4B) results | post-run |
| 20 | 2026-11-09 | seventh entry | Gemma-4B 128-token re-run; G2a | pre-run |
| 21 | 2026-11-10 | (unnumbered) | G1b results (success rule not met) | post-run |
| 22 | 2026-11-10 | eighth entry | G2a at 256 tokens | pre-run |
| 23 | 2026-11-10 | ninth entry | experiment R design and P1-P6 | pre-run |
| 24 | 2026-11-10 | tenth entry | Gemma-4B E3d minimal rule | pre-run |
| 25 | 2026-11-10 | eleventh entry | build facts R and GE3d | build |
| 26 | 2026-11-11 | twelfth entry | G2a results | post-run |
| 27 | 2026-11-12 | thirteenth entry | G2b and GE3d run 1 | post-run |
| 28 | 2026-11-12 | fourteenth entry | amendment of Gemma gates G8/G8b/G9 (parsed-only) | pre-run amendment |
| 29 | 2026-11-12 | fifteenth entry | GE3d run 2 results | post-run |
| 30 | 2026-11-12 | sixteenth entry | R1 results | post-run |
| 31 | 2026-11-12 | seventeenth entry | R2, R3 results; P1-P6 verdicts | post-run |
| 32 | 2026-11-14 | eighteenth entry | Gemma-4B reverse control (N_all) | pre-run |
| 33 | 2026-11-14 | nineteenth entry | role isolation (E3d-mirror) | pre-run |
| 34 | 2026-11-15 | twentieth entry | build facts reverse control + role isolation | build |
| 35 | 2026-11-15 | twenty-first entry | GE3dN results | post-run |
| 36 | 2026-11-15 | twenty-second entry | owner decisions; reference verification | decision |
| 37 | 2026-11-15 | twenty-third entry | order and generality (OG) | pre-run |
| 38 | 2026-11-15 | twenty-fourth entry | OG build facts | build |
| 39 | 2026-11-23 | twenty-fifth entry | role-binding battery | pre-run |
| 40 | 2026-11-23 | twenty-sixth entry | battery build facts | build |
| 41 | 2026-11-23 | twenty-seventh entry | approval of battery stimuli | approval |
| 42 | 2026-11-28 | twenty-eighth entry | OG and BAT-1..4 results; QUALIFY empty | post-run |
| 43 | 2026-11-28 | twenty-ninth entry | final round design (F1, F2, blocks, D-1, D-2, part 5) | pre-run |
| 44 | 2026-11-28 | thirtieth entry | final round build facts; part 5 result | build + offline result |
| 45 | 2026-11-28 | thirty-first entry | FIN-1/2/3 results; FIN-4 QUALIFY | post-run |
| 46 | 2026-11-28 | thirty-second entry | look-alike test (LA1) | pre-run |
| 47 | 2026-11-28 | thirty-third entry | FIN-4 results (B1 failed) | post-run |
| 48 | 2026-11-28 | thirty-fourth entry | correction: Gemma-4B E3d whole-time gain -0.2, not 0.0 | correction (docs only) |
| 49 | 2026-11-28 | thirty-fifth entry | InternVL fp16/bf16 run mix; hardcoded dtype config fields; six_model rename | facts (docs only) |
| 50 | 2026-11-28 | thirty-sixth entry | LA1 results: conversion account as computed; convert-anyway caveat | post-run |
| 51 | 2026-11-28 | thirty-seventh entry | post-hoc x5 counts per cell A-F; A vs C' not a clean conversion contrast | post-hoc, descriptive |
| 52 | 2026-11-28 | thirty-eighth entry | mechanism inventory; layer / head localisation; block-minus-random contrasts | post-hoc, descriptive |
| 53 | 2026-11-28 | thirty-ninth entry | LW1 layer-window localisation on held-out prompts | pre-run |
| 54 | 2026-11-28 | fortieth entry | WD1 shared-wording test | pre-run |
| 55 | 2026-11-28 | forty-first entry | LW1 results: 3 of 3 supported; Gemma-4B window [20,24) | post-run |
| 56 | 2026-11-28 | forty-second entry | WD1 results: not-wording account (55% / 73% / 41%) | post-run |
| 57 | 2026-11-28 | forty-third entry | correction: Qwen-3B E3d whole-time gain +3.2 (274 -> 288 of 432), not +3.3 | correction (docs only) |
| 58 | 2026-12-05 | forty-fourth entry | correction: FINDINGS header "all four models" -> "all six models" (fix made 2026-11-28) | correction (docs only) |
| 59 | 2026-12-05 | forty-fifth entry | window-size sweep: design (k = 1, 2, 4, 6, 8; discovery on original prompts, held-out on LW1 lead-ins, random-words control); post hoc, exploratory | pre-run |
| 60 | 2026-12-05 | forty-sixth entry | window-size sweep: stride 2, shared-prefix reuse rule, Gemma start range | pre-run |
| 61 | 2026-12-05 | forty-seventh entry | window-size sweep: stop rule and how saving is counted | pre-run |
| 62 | 2026-12-06 | forty-eighth entry | three statistics checks on stored data (image permutation, cluster vs key bootstrap, Gemma parse sensitivity) | pre-computation |
| 63 | 2026-12-06 | forty-ninth entry | cluster-bootstrap intervals for the claim counts | pre-computation |
| 64 | 2026-12-06 | fiftieth entry | window-size sweep: match rule for the sweep runs (at least 411 of 432) | pre-run |
| 65 | 2026-12-17 | fifty-first entry | text-only Qwen2.5 base and Instruct language models (3B, 1.5B), cells A and B; post hoc, exploratory; addendum: Instruct system prompt "You are a helpful assistant." | pre-run |
| 66 | 2026-12-21 | fifty-second entry | slot-order test (cell A re-run, S1 minute only, S2 "M minutes past H"); post hoc, exploratory; Qwen2.5-VL-3B, InternVL3-2B, Gemma-3-4B | pre-run |
| 67 | 2026-12-21 | amendment to the fifty-second entry | smoke gate changed from >= 9 of 10 to >= 5 of 10 per cell (as LA1, WD1); the block says "not counted as a separate dated entry", but its line starts `**2026-` and is counted here | pre-run (amendment) |
| 68 | 2026-12-21 | fifty-third entry | slot-order follow-up with JSON answers (cell A re-run, S2b minute first, S3 hour first); also states the fifty-second outcome (not interpretable); pre-registered exploratory; parser extended by one sentence before any run | pre-run |
| 69 | 2026-12-21 | fifty-fourth entry | RESULTS of the fifty-third entry (SO2): verdict MIXED; descriptive S2b / S3 overlap counts; counting note | results |
| 70 | 2026-12-29 | fifty-fifth entry | recency test (SO3): a room number as the last number mentioned; pre-registered exploratory | pre-run |
| 71 | 2026-12-29 | fifty-sixth entry | attention block on the text-only language models (SO4) | pre-run |
| 72 | 2026-12-29 | fifty-seventh entry | paraphrases of the cell A sentence (SO5) | pre-run |
| 73 | 2026-12-29 | fifty-eighth entry | ten random draws per key (SO6) | pre-run |
| 74 | 2026-12-29 | fifty-ninth entry | which words make the role error common (SO7) | pre-run |
| 75 | 2026-12-29 | sixtieth entry | RESULTS of SO3 to SO7, with descriptive post hoc counts | results |
| 76 | 2026-12-29 | sixty-first entry | correction from the final number check: Gemma-4B D-1 32 -> 44 (not 30 -> 34); clustered intervals for the description transplant and P3; September Qwen probe penalty 1.05 | correction (docs only) |

Note: the ordinal labels ("second", "third" ...) restart per day in the early entries and become a running count from the fifth entry on (2026-11-09); the running index # is added here and is not in the file.

## 8. Repo map
- **Core code (root):** `adapters.py` (model loading, all families), `clocks.py` / `balanced_clocks.py` (synthetic clocks), `eval_behavior.py`, `describe_check.py`, `text_only_v2.py`, `conversion_test.py`, `cap_check.py`, `textnorm.py`, `mech_lib.py` (hooks, BlockState, bootstrap), `mech_e1.py`, `mech_e2.py`, `mech_e3.py` (E3a-f, role isolation), `gemma_diag.py`, `make_styled_set.py`, `prep_ticktock_photos.py`, `order_generality.py`, `battery.py`, `battery_blocks.py`, `final_round.py`, `lookalike.py`, `lw1.py`, `wd1.py`; early phase: `probe.py`, `intervene.py`, `analyze.py`, `analyze_replication.py`, `compare_models.py`, `compare_families.py`. [`git ls-files`]
- **Analysis scripts:** `analysis/` (one per run, e.g. `analyze_E1.py`, `analyze_E2.py`, `analyze_GE3d.py`, `analyze_role_isolation.py`, `analyze_order_generality.py`, `analyze_battery.py`, `analyze_final_round.py`, `analyze_final_blocks.py`, `analyze_lookalike.py`, `analyze_LW1.py`, `analyze_WD1.py`, `analyze_image_role_errors.py`, `error_split.py`, merge scripts `merge_*.py`).
- **Tests:** `tests/` (offline, tiny random Gemma / fabricated data).
- **Notebooks:** `kaggle/notebook_<name>.ipynb` (A, B, C, D, D2, D2pp, D3IVL, D3Q, D3, D4, E, F1a, F1b, F2, G0, G0b, G0c, G1, G1b, G2a, G2b, GE3d, GE3dN, Q, R1-R3, OG, BAT1-6, FIN1-4, LA1, LW1, WD1).
- **Run history:** `docs/run_history.md`, a chronological table of all 61 Kaggle GPU runs (2026-09-20 to 2026-12-21). It gives date, models, dtype from the log lines, STATUS hours and PREREG entries, grouped into ten phases. Recorded hours total 101.44 (46 runs), with 15 runs unknown.
- **Reports:** `FINDINGS.md` (living summary), `PREREG_MECHANISM.md` (pre-registration + append-only log), `results/comparison/six_model_table.md` (four-model rp 1.05 version: `results/comparison_rp105/four_model_table.md`), `results/mech_e3/*_report.txt`, `results/mech_e1/E1_report.txt`, `results/mech_e2/E2_report.txt`, `results/gemma/*_report.txt`, `results/styles/R1_report.txt`, `R2_R3_report.txt`, `results/order_generality/order_generality_report.txt`, `results/battery/battery_report.txt`, `results/final/final_round_report.txt`, `results/final/final_blocks_report.txt`, `results/lw1/lw1_report.txt`, `results/wd1/wd1_report.txt`, `results/mechanism_E0/image_role_errors_report.txt`.
- **Merged results:** `results/<model>/` (behaviour, describe, conversion), `results/mech_e1|mech_e2|mech_e3|mech_e3_roleiso|mech_e3_Nblock/`, `results/gemma/`, `results/styles/`, `results/photos/` (labels and manifest only, no images), `results/order_generality/`, `results/battery/`, `results/final/`, `results/lookalike/`, `results/lw1/`, `results/wd1/`; merge logs `results/_*_merge_log.json`. Raw Kaggle unzips are kept in `match_<run>_results/` (tracked in git: 1063 files). **G1b is NOT merged** (kept in `match_G1b_results/`). [F§7; `git ls-files`]
- **Kaggle datasets:** **clock-code** = the code files at the dataset root (local copy `kaggle/upload_D/clock-code/`: 23 .py files incl. `lookalike.py`, `lw1.py`, `wd1.py`); **clock-data** = `data/` (500 clocks + `data.csv`), `data_positions/` (480 + `data.csv`), `data_balanced/` (480 + `data.csv`) (which folders a notebook needs differs per notebook); **clock-prior** = `prior/<model>/{conversion_test.csv, describe.csv}` for qwen2.5-vl-3b/7b, internvl3-2b/8b (Qwen = rp 1.0; rp 1.05 copy in `kaggle/upload_D/clock-prior_rp105/`) plus `gemma-3-4b-it` (local copy `kaggle/upload_D/clock-prior/prior/`, `kaggle/upload_prior_gemma/`). [notebook input tables in `kaggle/*.ipynb`; folder listing]
- **Not in git:** `*.zip`, `data/`, `data_balanced/`, `data_positions/`, styled sets, real photos (`data_photos*`), probe activations. [`.gitignore`]

## 9. Housekeeping status
- **Last commit:** `4f623d8d799a4be8656e3df64ef154f3cb5c5530` "LW1 result: layer-window localisation replicates on held-out prompts in 3 of 3 models (entry 41)". [`git log`, checked 2026-11-28]
- **Uncommitted (2026-11-28, after the WD1 analysis):** this file, `FINDINGS.md` (section 28), `PREREG_MECHANISM.md` (forty-second entry), new `results/wd1/` and `match_WD1_results/`; also untracked from before: `match_LA1_results/`, `match_LW1_results/`, `clock_paper_handover.md` (not written by the analysis). At `4f623d8`, `main` was even with `origin/main` (local tracking ref; not fetched). [`git status`; `git rev-list --left-right --count origin/main...main` = 0 0]
- **GitHub:** `ibo-agentic/clock-interp` (`origin`). [`git remote -v`]
- **OSF archive (osf.io/6g5dv):** given by the owner; **not recorded in any repo file and not verified here**.
- **Known repo issues:**
  - **Description the paper must not repeat:** the twenty-ninth entry (item 3) says "C' differs from A only in the conversion (the minute hand is still described as a hand)". The prompts differ in the minute clause by "the number N" -> "minute M" (wording and value), so the contrast is conversion + wording + value range (F§25 post-hoc note; P:37th). The entry is append-only and stays as written.
  - **InternVL dtype differs between runs (fp16 vs bf16) because the adapter reads the global `CLOCK_DTYPE`** (section 2 note); recorded in the thirty-fifth deviations entry.
  - `conversion_test.py:258` and `text_only_v2.py:224` write a hardcoded `"dtype": "float16"` into every run config; wrong for the Gemma runs (bf16 per the logs): `results/gemma-3-4b-it/conversion_test_run_config.json`, `..._s1_thin.json`, `..._s2_ticks.json`, `results/gemma-3-4b-it/run_config.json`, `results/gemma-3-12b-it/conversion_test_run_config.json`, `results/gemma-3-12b-it/run_config.json` (and their `match_` copies). The generated `six_model_table.md` footer says "dtype is float16 for all four", also wrong for Gemma. The true dtype is the "Loading ... in" log line. Old outputs not changed (P:35th).
  - Fixed 2026-11-28: the FINDINGS header date, the stale E2 row of FINDINGS §2, the FINDINGS §5 status lists (marked superseded), the Gemma-4B "0.0" whole-time gain (now -0.2), and the `four_model_*` names of the six-model table (now `results/comparison/six_model_*`, byte-identical; `results/comparison_rp105/four_model_*` really has four models and keeps its name). `PREREG_MECHANISM.md` line 11 still says `four_model_table.md` (append-only file; the rename is recorded in the thirty-fifth entry), and `results/gemma/G2b_compare_families.txt` (a run log) keeps the old name.
  - `README.md` describes the early Qwen-3B phase at rp 1.05 (e.g. wrong-given-both 66.0% vs the headline 70.5%); a note at its top (2026-11-28) says these numbers are superseded by FINDINGS.md.
  - `probe_output/probe_results/summary_table.csv` column `r2_correct` holds absurd values (known artifact). [README]
  - Kaggle downloads arrive wrapped (`FIN_x results.zip` containing `mech_FINx_results.zip`); root folder holds many large zips (git-ignored).

## 10. References (`refs/related_work.bib`, 34 entries; status from each entry's `note`; details in `refs/VERIFICATION_LOG.md`)
| # | Key | Title (short) | arXiv / URL | Status |
|---|---|---|---|---|
| 1 | choi2026tickTockVQA | It's Time to Get It Right (TickTockVQA) | 2603.08011 | VERIFIED; venue CONFIRMED (CVPR 2026 Findings, arXiv comment) |
| 2 | ticktockvqa_segmented_mirror | TickTockVQA-segmented (HF mirror) | HF dataset | VERIFIED (page exists) |
| 3 | ravulapalli2026legible | Legible Failures | 2609.11216 | VERIFIED; preprint |
| 4 | karim2026attentiondeficits | Attention Deficits in Language Models | 2602.19239 | VERIFIED; preprint |
| 5 | wang2026knowing | Knowing Isn't Always Saying | 2608.22916 | VERIFIED; venue CONFIRMED (EMNLP 2026 Main); discrepancy with the report noted |
| 6 | hong2026excise | EXCISE (medical QA) | 2610.35558 | VERIFIED; preprint |
| 7 | qu2026fourstage | Four-Stage Decomposition of Word-Problem Solving | 2609.17804 | VERIFIED; venue UNCONFIRMED |
| 8 | fu2025haveMLLMs | Have MLLMs Really Learned to Tell the Time | 2505.10862 | VERIFIED; venue UNCONFIRMED |
| 9 | hu2026statebeyondappearance | State Beyond Appearance (dial-based measurement) | 2604.26614 | VERIFIED; preprint |
| 10 | shkolnikov2026geometry | Do Foundation Models Know Geometry? | 2603.06459 | VERIFIED; preprint |
| 11 | campbell2024binding | Limits of VLMs ... Binding Problem | 2411.00238 | VERIFIED; venue UNCONFIRMED |
| 12 | assouel2025visualsymbolic | Visual Symbolic Mechanisms | 2506.15871 | VERIFIED; preprint |
| 13 | kang2026linearmechanisms | Linear Mechanisms for Spatiotemporal Reasoning in VLMs | 2601.12626 | VERIFIED; venue UNCONFIRMED |
| 14 | feng2024bind | How do Language Models Bind Entities in Context? | 2310.17191 | VERIFIED; venue UNCONFIRMED; discrepancy noted |
| 15 | gurarieh2025mixing | Mixing Mechanisms | 2510.06182 | VERIFIED; venue CONFIRMED (ICLR 2026 Main) |
| 16 | takagi2025multiattribute | Multi-Attribute Confounding through Numerical Attributes | 2511.04053 | VERIFIED; venue CONFIRMED (IJCNLP-AACL 2025) |
| 17 | geva2023dissecting | Dissecting Recall of Factual Associations | 2304.14767 | VERIFIED; venue CONFIRMED (EMNLP 2023) |
| 18 | zhang2024arithmetic | Interpreting and Improving LLMs in Arithmetic Calculation | 2409.01659 | VERIFIED; venue CONFIRMED (ICML 2024) |
| 19 | sandoval2025evenheads | Even Heads Fix Odd Errors | 2508.19414 | VERIFIED; preprint |
| 20 | wu2025variablebinding | How Do Transformers Learn Variable Binding | 2505.20896 | VERIFIED; venue CONFIRMED (ICML 2025 proceedings) |
| 21 | saxena2025lostintime | Lost in Time: Clock and Calendar Understanding | 2502.05092 | VERIFIED; venue CONFIRMED (ICLR 2025 workshop) |
| 22 | dai2024binding | Representational Analysis of Binding in LMs | 2409.05448 | VERIFIED; venue UNCONFIRMED |
| 23 | saravanan2025incontextbinding | Mechanisms for In-Context Vision Language Binding | 2505.22200 | VERIFIED; venue CONFIRMED (CVPR 2025 workshop) |
| 24 | stolfo2023mechanistic | Mechanistic Interpretation of Arithmetic Reasoning | 2305.15054 | VERIFIED; venue CONFIRMED (EMNLP 2023) |
| 25 | nikankin2024arithmetic | Arithmetic Without Algorithms | 2410.21272 | VERIFIED; preprint |
| 26 | mamidanna2025allforone | All for One: LLMs Solve Mental Math at the Last Token | 2509.09650 | VERIFIED; venue CONFIRMED (EMNLP 2025 Main) |
| 27 | baeumel2025lookahead | The Lookahead Limitation | 2502.19981 | VERIFIED; venue UNCONFIRMED |
| 28 | mueez2026gauge | VLMs for Analog Gauge Reading | 2608.17723 | VERIFIED; submitted to a journal (not yet accepted) |
| 29 | lin2025measurebench | Do VLMs Measure Up? (MeasureBench) | 2510.26865 | VERIFIED; preprint |
| 30 | oh2026rebinding | Retrieval-conditioned rebinding circuit | 2606.08644 | VERIFIED; preprint |
| 31 | dai2026cellbased | Cell-Based Representation of Relational Binding | 2604.19052 | VERIFIED; preprint |
| 32 | nooralahzadeh2026arbitration | Arbitration Failure, Not Perceptual Blindness | 2604.09364 | VERIFIED; preprint |
| 33 | safar2025clockbench | ClockBench | web page | PARTLY VERIFIED (page exists; no date) |
| 34 | inoue_howais_substack | How AIs Fail at Reading Clocks (blog) | none | UNVERIFIED (not found) |
