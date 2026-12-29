# Run history — every Kaggle GPU run, first to the SO3-SO7 runs (facts only; 2026-11-28, extended 2026-12-21 and 2026-12-29)

**How to read this file.**
- **Grouping and numbering.** Runs are grouped by phase. Within a phase they are in start order. The `#` column is the global start order across the whole project, so the full chronology can be read by sorting on `#`.
- **Run ID.** This is the notebook name (`kaggle/notebook_<ID>_*.ipynb`). The raw outputs are in `match_<ID>_results/`, or in the named folder for notebooks A, B and C.
- **Date.**
  - For runs with an `env.txt`, the date is the UTC start time recorded there (LW1 and WD1: `match_<ID>_results/inner/env.txt`).
  - For the November 5 Qwen session, it is the `date_utc` field of the run configs.
  - For the September runs, it is the file dates inside the archived zip, with no time zone recorded.
  - The PREREG entry dates are calendar dates as written in the entries. The local file times in this repo are +05:30, and at +05:30 several runs fall on the next calendar day. For example, GE3d run 2 started 2026-11-11 19:45 UTC, which is 2026-11-12 01:15 at +05:30, the date of its pre-run amendment (entry #28).
- **dtype.** Taken from the "Loading <model> in <dtype>" lines in the run's `logs/*.log`, written as fp16 / bf16 / fp32. Where no log was archived, the column says so.
- **Hours.** This is `total wall time` from the run's `STATUS.txt`. In the notebooks it is measured from the input-copy cell (`T_START`) to the final cell (checked in `notebook_WD1_shared_wording.ipynb`; every STATUS file has the same format). It is one Kaggle session (2 x T4 where recorded: PREREG entry #2; README "Option A"). It excludes session start-up before that cell. It is not multiplied by the number of GPUs. Kaggle's own quota counter is not recorded anywhere in the repo. "unknown" means that no STATUS file or log with a duration exists.
- **PREREG entries.**
  - Entries are given as the running index `#n` of `docs/HANDOVER_FACTS.md` section 7, which lists all 75 entries (lines starting `**2026-`) of the `PREREG_MECHANISM.md` deviations log. The label as written in the file is given where useful.
  - "pre" is the entry written before the run and "post" is the entry that records its result.
  - §0 to §6 are the numbered sections of the original pre-registration (written 2026-11-05).
- **Result.** One line, as computed and recorded. Sources are FINDINGS.md and the PREREG entries named; nothing was recomputed for this file.
- **Abbreviations.** Q3B / Q7B = Qwen2.5-VL-3B / 7B-Instruct, I2B / I8B = InternVL3-2B / 8B-hf, G4B / G12B = Gemma-3-4B / 12B-it. RB = role-binding errors (full swaps + one-way leaks).

---

## Phase 1. Image seeing and reading

| # | Run ID / notebook | Date | What it tested | Models | dtype | Hours | Result | PREREG |
|---|---|---|---|---|---|---|---|---|
| 1 | Step 1 behaviour (`clock_behavior.ipynb`; `clock_step1.zip`) | 2026-09-20 | Can the model read the time off 500 synthetic clocks? | Q3B | not logged (no log archived; README says float16 on T4) | unknown | Exact HH:MM 1.8% (n=500), at the checkpoint's repetition penalty 1.05. | none (before the PREREG; disclosed in §0) |
| 2 | Step 1 full (`clock_step1_full.zip`) | 2026-09-20 | Does a "describe the hands, then answer" prompt help? | Q3B | not logged | unknown | Describe prompt exact 2.2% (n=500). | none (§0) |
| 3 | Step 2 describe (`clock_step2.zip`) | 2026-09-21 | Does the model describe each hand correctly on 480 clocks with known hand positions? | Q3B | not logged | unknown | Minute hand described right 82% (±1 number); answer still wrong in 66.0% of 147 clocks with both hands right. Superseded by the rp 1.0 headline (70.5% of 122). | none (§0) |
| 4 | Step 2 probe (`clock_probe_results.zip`) | 2026-09-21 | Is the minute-hand angle linearly decodable from hidden states? | Q3B | not logged | unknown | Probe R² 0.94 at layer 21; vision encoder R² 0.96; 12-way about 95%. | none (§0) |
| 5 | Step 3 interventions (`clock_final.zip`) | 2026-09-21 | Does patching or steering image-token states move the stated minute? | Q3B | not logged | unknown | Image-token patching transfers the minute (up to 100% at some layers); final-token patching 0% at every layer. | none (§0) |
| 6 | Qwen-7B Steps 1-3 (`run_model.sh`; first archived in `clock_replication.zip`) | by 2026-09-27 | Same behaviour, describe, text-only, probe and patching on the 7B. | Q7B | not logged | unknown | The 7B results that fed the cross-model depth claim tested in run 7 (3B 63% vs 7B 83%, chosen after looking at the data). | none (§0) |
| 7 | Step 3 replication (`clock_replication.zip`) | 2026-09-26/27 | Does "7B keeps the minute in image tokens longer than 3B" hold on fresh pairs? | Q3B, Q7B | not logged | unknown | **Failed replication:** 75.6% (n=55) vs 72.0% (n=93), diff +3.6 [-7.9, +15.0], p 0.5433. | none (§0) |
| 8 | Step 4 heads (`heads.py`; `clock_all_results.zip`) | 2026-09-27 | Which attention heads read the minute out of image tokens? | Q3B | not logged | unknown | 16 heads at layer 22, 0 significant; the all-heads positive control was also 0%, so the head-patching path was flagged as not reaching generation (not trusted). | none (§0) |
| 32 | R1 (`notebook_R1_styles_small_models`) | 2026-11-11 19:48 | Do the clock results hold on two new clock styles (thin hands, ticks only)? | Q3B, I2B, Q7B | Q fp16, **I2B fp16** | 2.90 | All covered predictions hold (P1 exact ≤ 20%, P2 image-effect signs unchanged). | pre #23 (ninth), #25 (eleventh); post #30 (sixteenth) |
| 33 | R2 (`notebook_R2_styles_gemma4b`) | 2026-11-11 21:24 | Same styles on Gemma-4B. | G4B | bf16 | 6.65 | P3 not supported (S2 matching +9.0 [+3.7, +14.3] vs blank); P5 not supported (S2 leaks 45 < bar 54). | pre #23, #25; post #31 (seventeenth) |
| 34 | R3 (`notebook_R3_photos_five_models`) | 2026-11-11 22:45 | Reading 500 real clock photos (evaluation only). | Q3B, Q7B, I2B, I8B, G4B | Q fp16, I2B/I8B bf16, G4B bf16 | 4.81 | Exact 0.4-3.6% in all five; P6 not supported (photo hour 17.6% and 16.0% < 25% for Q7B, I8B). | pre #23, #25; post #31 |

## Phase 2. Text route (text-only prompt, conversion test, describe and behaviour baselines; third family)

| # | Run ID / notebook | Date | What it tested | Models | dtype | Hours | Result | PREREG |
|---|---|---|---|---|---|---|---|---|
| 9 | Qwen text-only and conversion session (no notebook or STATUS archived; `results_v2/`, `conv_results.zip`, `*_rp105*` files) | 2026-11-05 02:54-04:50 UTC | Can the model convert "minute hand at N" to minutes in text only, and does a clock image help or hurt? | Q3B, Q7B | not logged (run-config field says float16; this field is hardcoded, P #49) | unknown | Rp 1.05 sensitivity set; e.g. Q3B 46 text-only leaks of 432 (40 at rp 1.0, run 14). | none (§0 table) |
| 10 | A (`notebook_A_internvl3_2b`) | 2026-11-05 06:33 | InternVL3-2B text-only, conversion, describe and behaviour; Q3B describe re-check. | I2B (+ Q3B describe) | fp16 | 1.07 | I2B behaviour exact 8.8%; 117 text-only leaks of 432; headline I2B files. | none (§0) |
| 11 | B (`notebook_B_internvl3_8b`) | 2026-11-05 06:35 | Same for InternVL3-8B. | I8B | fp16 | 1.26 | I8B behaviour exact 9.8%; text-only near ceiling. | none (§0) |
| 12 | C (`notebook_C_rerun_probe`) | 2026-11-05 08:22 | I8B text-only and conversion at 64 tokens (cap check); minute probe on I2B. | I8B, I2B | fp16 | 1.54 | At 64 tokens 125 of 2016 text-only and 21 of 1728 conversion replies still hit the cap, so 128 tokens were used instead (run 13). The I2B probe is not summarised in FINDINGS. | none (§0) |
| 19 | Q (`notebook_Q_qwen_rp1_regenerate`) | 2026-11-06 19:47 | Re-generate all Qwen baselines at repetition penalty 1.0 (text-only, conversion, describe, behaviour, E3e/E3f, text-light pilot). | Q3B, Q7B | fp16 | 3.23 | Headline Qwen numbers: Q3B leaks 40, both-hands-right set 122; E3e Q3B **mixed** (-13.1 [-23.8, -3.3]); pilot Q3B 0.093 < 0.15 floor. | pre #6 (fourth, rp 1.0 decision); post #7 |
| 23 | G0 (`notebook_G0_gemma_smoke`) | 2026-11-08 08:24 | Do Gemma-3 models run in fp16? | G4B, G12B | fp16 | 0.14 | **Failed:** non-finite logits on every prompt for both models. | no pre-run entry; result in #13 (2026-11-08 third, item 1) |
| 24 | G0b (`notebook_G0b_gemma_precision`) | 2026-11-08 09:47 | Gemma in bf16 and fp32. | G4B, G12B | G4B fp16 (diag), bf16, fp32; G12B bf16 | 0.16 | 4B bf16 and fp32 pass; 12B bf16 out of memory. | pre #13; post #14 |
| 25 | G0c (`notebook_G0c_gemma12b_memory`) | 2026-11-09 08:39 | Gemma-12B with a memory cap and disk offload. | G12B | bf16 | 0.13 | Pass at the first cap. | pre #15 (fourth, 2026-11-08); post #16 |
| 26 | G1 (`notebook_G1_gemma4b_pipeline`) | 2026-11-09 08:42 | Full Gemma-4B pipeline: text-only, conversion, describe, behaviour (+ fp32 cross-check), probe. | G4B | bf16 (+ fp32 cross-check) | 6.88 | Behaviour exact 0.4%; probe 88.5% (last token, layer 15) while 4.0% of answers have the right minute. | pre #15, #17, #18; post #19 |
| 27 | G1b (`notebook_G1b_gemma4b_cap128`) | 2026-11-09 18:37 | Gemma-4B text-only and conversion at 128 tokens. | G4B | bf16 | 2.49 | Pre-registered success rule **not met** (6 cap hits) → 32-token numbers stay primary; not merged. | pre #20 (seventh); post #21 |
| 28 | G2a (`notebook_G2a_gemma12b_text_conversion`) | 2026-11-11 05:27 | Gemma-12B text-only and conversion at 256 tokens. | G12B | bf16 | 4.40 | Cap rule met (0 hits). | pre #20, #22 (eighth); post #26 (twelfth) |
| 29 | G2b (`notebook_G2b_gemma12b_describe_behaviour`) | 2026-11-11 10:46 | Gemma-12B describe and behaviour. | G12B | bf16 | 4.29 | Behaviour exact 2.8%; both hands right 23.1%. | pre #17 (fifth); post #27 (thirteenth) |

## Phase 3. Mechanism (gates, E3, E1, E2, Gemma E3d, role isolation)

| # | Run ID / notebook | Date | What it tested | Models | dtype | Hours | Result | PREREG |
|---|---|---|---|---|---|---|---|---|
| 13 | D (`notebook_D_mechanism_E3`) | 2026-11-05 15:36 | Verify gates + E3 (logit lens, patching, edge knockout); I8B 128-token re-run and E3e pilot. | Q3B, I2B, Q7B, I8B | fp16 | 1.88 | **Gate crash** (cross-device error in G4; G2 failed Q3B 0.85, I2B 0.83); no mechanism result. The I8B 128-token re-run and E3e pilot ran. | §4; pre #1; post #2 |
| 14 | D2, first gate-only run (no result folder in the repo) | 2026-11-06 (entry date) | Gates only, after the multi-GPU fix. | Q3B, I2B, Q7B | not archived | unknown | Numbers "as reported by the user" in #4: Q3B G2-own 0.93, G8b 0.72; Q7B G8b 0.94, G7b 1/20, G8 0.0. | pre #3; result quoted in #4 (second) |
| 15 | D4 (`notebook_D4_hookfree`) | 2026-11-06 08:13 | Hook-free parts: E3e transplant, E3f hour-12, text-light pilot (rp 1.05). | Q3B, I2B, Q7B | fp16 | 1.16 | E3e Q3B language-side at rp 1.05 (-0.9 [-10.8, +9.0]); pilot Q3B 0.109. | pre #4; post #5 (third) |
| 16 | D2' (`notebook_D2_gate_only`; `match_D2_results`) | 2026-11-06 08:14 | Gates again with the fp32 eager attention fix. | Q3B, I2B, Q7B | fp16 | 0.31 | I2B passes all gates; Q3B fails G2-own 0.93, G8b 0.72; Q7B fails G8b 0.94 → repetition penalty diagnosed. | pre #4; post #5 |
| 17 | D3-IVL (`notebook_D3IVL_E3abcd_internvl3_2b`) | 2026-11-06 18:59 | E3a-d on InternVL3-2B. | I2B | fp16 | 1.48 | E3d **not supported** (leaks 117 → 28, +22.5 [+17.4, +27.5], but random control +3.0 > 2); E3b supported; E3c not supported. | §4; pre #3, #6; post #7 |
| 18 | D2'' (`notebook_D2pp_gate_rp1`) | 2026-11-06 19:00 | Qwen gates at repetition penalty 1.0. | Q3B, Q7B | fp16 | 0.33 | All gates pass (Q3B G2-own 0.97, G8b 1.0; Q7B 1.0 / 1.0). | pre #5, #6; post #7 |
| 20 | D3-Q (`notebook_D3Q_E3abcd_qwen`) | 2026-11-07 05:30 | E3a-d on Qwen (E3d minimal on 7B). | Q3B, Q7B | fp16 | 3.17 | E3d Q3B **supported** (leaks 40 → 13, +9.3 [+5.8, +13.0]); Q7B not supported (6 → 2); E3b and E3c supported for Q3B. | §4; pre #6; post #11 |
| 21 | E (`notebook_E_E1_knockout`) | 2026-11-07 05:32 | E1: block image attention by layer window. | I2B, Q7B, I8B, Q3B | fp16 | 11.34 | I2B machinery check **invalid** → exploratory; Q7B and I8B gate G5 failed (not evaluated); Q3B ran (exploratory). | §5; pre #9, #10; post #11 |
| 22 | F1a (`notebook_F1a_E2_patching`) | 2026-11-08 08:11 | E2: cross-clock image-token patching (standard and text-light). | I2B | fp16 | 2.79 | Minute-hand-region rule **not supported**; text-light positive control works (+34-36 points all tokens). | §6; pre #9, #10, #12; post #14 |
| 30 | GE3d run 1 (`notebook_GE3d_gemma4b_e3d_min`; `match_GE3d_results`) | 2026-11-11 11:34 | Gemma-4B E3d minimal, behind verify gates. | G4B | bf16 | 0.48 | **Gates G8 / G8b / G9 failed** (prose replies without ':'); E3d skipped. | pre #24 (tenth), #25; post #27 |
| 31 | GE3d run 2 (`match_GE3d_v2_results`) | 2026-11-11 19:45 | Same, with gates amended to parsed keys. | G4B | bf16 | 1.13 | E3d **supported** (exploratory): leaks 131 → 25, +21.3 [+16.0, +26.6]. | pre #28 (fourteenth, amendment); post #29 (fifteenth) |
| 35 | GE3dN (`notebook_GE3dN_gemma4b_reverse_control`) | 2026-11-14 22:26 | Role isolation (mirror / both blocks) on three models; Gemma reverse control (block minute token). | Q3B, I2B, G4B | Q fp16, **I2B bf16**, G4B bf16 | 2.84 | Role isolation **supported** Q3B and I2B, **not supported** G4B (R-3 random controls); Gemma reverse control **not interpretable** (V2 39.8% < 50%). | pre #32, #33, #34; post #35 (twenty-first) |

## Phase 4. Generality (order flip, date and other two-number tasks)

| # | Run ID / notebook | Date | What it tested | Models | dtype | Hours | Result | PREREG |
|---|---|---|---|---|---|---|---|---|
| 36 | OG (`notebook_OG_order_and_generality`) | 2026-11-23 04:19 | Hour-first order of the clock prompt; date task. | Q3B, I2B, Q7B, G4B | Q fp16, I2B bf16, G4B bf16 | 1.50 | Recency reading in all three small models (swaps 34 → 6, 44 → 0, 118 → 6); date prediction **not supported**. | pre #37, #38; post #42 (twenty-eighth) |
| 37 | BAT-1 (`notebook_BAT1_battery_text_image`) | 2026-11-23 04:36 | Role-binding battery: date, coordinates and scoreboard tasks, both orders, images, probe. | Q3B, I2B | Q3B fp16, I2B bf16 | 2.13 | Same three tasks, all battery runs: no role errors at the level seen in the clock (swaps + leaks per task 0-1, I2B 0-11); P-1 not evaluable (floor). | pre #39, #40, #41; post #42 |
| 38 | BAT-2 (`notebook_BAT2_battery_text_image`) | 2026-11-24 01:02 | Same battery. | G4B | bf16 | 3.65 | As BAT-1. | pre #39-#41; post #42 |
| 39 | BAT-3 (`notebook_BAT3_battery_text_image`) | 2026-11-24 01:04 | Same battery (size controls). | Q7B, I8B | Q7B fp16, **I8B bf16** | 4.32 | As BAT-1; QUALIFY list empty → BAT-5 / BAT-6 not run. | pre #39-#41; post #42 |
| 40 | BAT-4 (`notebook_BAT4_battery_text`) | 2026-11-24 22:24 | Same battery, text only. | G12B | bf16 | 1.33 | As BAT-1. | pre #39-#41; post #42 |

## Phase 5. Trigger tests (what makes the error appear: order, conversion, look-alike numbers)

The notebooks FIN-1 to FIN-4 are called "final round" in the files. They are grouped here because they test the trigger (order x conversion), not the localisation.

| # | Run ID / notebook | Date | What it tested | Models | dtype | Hours | Result | PREREG |
|---|---|---|---|---|---|---|---|---|
| 41 | FIN-1 (`notebook_FIN1_final_text`) | 2026-11-27 20:44 | Clock order x conversion 2 x 2 (cells A, B, C', D', C, D); money and eggs tasks. | Q3B, I2B, Q7B | Q fp16, I2B bf16 | 1.62 | F1: **conversion x order interaction** (RB A / B / C' / D': Q3B 42 / 6 / 6 / 0, I2B 117 / 10 / 21 / 2); task smoke gates skipped most money and eggs runs. | pre #43, #44; post #45 (thirty-first) |
| 42 | FIN-2 (`notebook_FIN2_final_text`) | 2026-11-27 20:45 | Same on Gemma-4B. | G4B | bf16 | 1.43 | G4B RB 143 / 14 / 4 / 0 (interaction); F2 (money, eggs) **not supported**. | pre #43, #44; post #45 |
| 43 | FIN-3 (`notebook_FIN3_final_describe`) | 2026-11-27 20:49 | Hour-first describe prompt with images (D-1, D-2). | Q3B, I2B, G4B | Q3B fp16, I2B bf16, G4B bf16 | 2.38 | D-1 **not supported** in any model; D-2 supported for Q3B only (70.5% → 52.1%). | pre #43, #44; post #45 |
| 44 | FIN-4 (`notebook_FIN4_final_blocks`) | 2026-11-28 03:55 | Slot blocks on InternVL3-2B money (the only qualifying cell). | I2B | bf16 | 0.26 | **Not interpretable**: validity B1 failed (85.4% < 90%). | pre #43 (QUALIFY in #45); post #47 (thirty-third) |
| 45 | LA1 (`notebook_LA1_lookalike`) | 2026-11-28 04:12 | Minute given as 1-12 with no conversion (cells E, F): look-alike numbers vs conversion. | Q3B, I2B, Q7B, G4B | Q fp16, I2B bf16, G4B bf16 | 0.66 | **Conversion account** as computed (RB(E) / RB(A) 24% / 44% / 16%); Q3B and I2B still multiplied by 5 in most E answers. | pre #46 (thirty-second); post #50 (thirty-sixth) |

## Phase 6. Final tests (localisation on held-out prompts; shared wording)

| # | Run ID / notebook | Date | What it tested | Models | dtype | Hours | Result | PREREG |
|---|---|---|---|---|---|---|---|---|
| 46 | LW1 (`notebook_LW1_layer_windows`) | 2026-11-28 09:10 | Does the 4-layer E3d window still carry the effect on 3 new lead-ins, against a window-level random control? | Q3B, I2B, G4B | Q3B fp16, I2B bf16, G4B bf16 | 3.03 | **3 of 3 supported**; window share 106% / 87% / 98%; Gemma window [20,24) from discovery. | pre #53 (thirty-ninth); post #55 (forty-first) |
| 47 | WD1 (`notebook_WD1_shared_wording`) | 2026-11-28 12:41 | Does changing the hour clause "the number H" → "hour H" remove the role errors? | Q3B, I2B, Q7B, G4B | Q fp16, I2B bf16, G4B bf16 | 0.64 | **Not-wording account**: RB(A'') / RB(A) 55% / 73% / 41%. | pre #54 (fortieth); post #56 (forty-second) |

## Phase 7. Post hoc window-size sweep (exploratory)

The five runs below have no `STATUS.txt` in their archives (`match_WS0..4_results/`), so their hours are **unknown**; no time was estimated. Dates are the UTC `date_utc` of each run's config, written right after the model was loaded (`window_sweep.py`), in start order. WS2 and WS3 ran about 1 minute apart, and so did WS1 and WS4.

| # | Run ID / notebook | Date | What it tested | Models | dtype | Hours | Result | PREREG |
|---|---|---|---|---|---|---|---|---|
| 48 | WS0 (`notebook_WS0_window_sweep_pilot`) | 2026-12-05 21:28 | Pilot: is the shared-prefix reuse allowed (replies identical to the stored LW1 replies, and how much time it saves)? | Q3B | fp16 | unknown (no STATUS file) | Reuse allowed: 1728 of 1728 replies identical to stored LW1; Gemma start range restricted (FINDINGS §30). | pre #59, #60, #61 (forty-fifth to forty-seventh) |
| 49 | WS2 (`notebook_WS2_sweep_internvl3_2b`) | 2026-12-05 22:48 | Window sizes k = 1, 2, 4, 6, 8, all start layers. | I2B | bf16 | unknown (no STATUS file) | No-block replies identical to stored LW1 on 432 of 432; gate G15 pass, smoke 5 of 5. Results: FINDINGS §30. | pre #59, #60, #61, #64 (fiftieth) |
| 50 | WS3 (`notebook_WS3_sweep_gemma4b_k1_2`) | 2026-12-05 22:50 | Window sizes k = 1, 2; start layers 14-28. | G4B | bf16 | unknown (no STATUS file) | No-block replies identical on 432 of 432 (WS3 and WS4 together); gate G15 pass, smoke 5 of 5. Results: FINDINGS §30. | pre #59, #60, #61, #64 |
| 51 | WS1 (`notebook_WS1_sweep_qwen3b`) | 2026-12-06 05:33 | Window sizes k = 1, 2, 4, 6, 8, all start layers. | Q3B | fp16 | unknown (no STATUS file) | No-block replies identical to stored LW1 on 432 of 432; gate G15 pass, smoke 5 of 5. Results: FINDINGS §30. | pre #59, #60, #61, #64 |
| 52 | WS4 (`notebook_WS4_sweep_gemma4b_k4_6_8`) | 2026-12-06 05:35 | Window sizes k = 4, 6, 8; start layers 14-28. | G4B | bf16 | unknown (no STATUS file) | See WS3; Gemma parts WS3 and WS4: no-block replies identical across the parts, 432 of 432. Results: FINDINGS §30. | pre #59, #60, #61, #64 |

## Phase 8. Post hoc text-only models (exploratory)

| # | Run ID / notebook | Date | What it tested | Models | dtype | Hours | Result | PREREG |
|---|---|---|---|---|---|---|---|---|
| 53 | base_llm (`base_llm_run.ipynb`, script `run_base_llm.py`) | 2026-12-17 | Do the text-only language models behind the small VLMs make the same role error in cells A and B (432 keys each)? Four models, one session, Tesla T4. | Qwen2.5-3B, -3B-Instruct, -1.5B, -1.5B-Instruct | fp16 | 0.61 (sum of the four per-model wall times from the Kaggle log, 36.8 min including model downloads: 6.9 + 4.5 + 18.1 + 7.3 min; **not a STATUS total**) | Role errors cell A → B (of 390): 3B 107 → 7, 3B-Instruct 119 → 10, 1.5B-Instruct 71 → 12; base 1.5B gave no scorable answers (FINDINGS §31). | pre #65 (fifty-first, with addendum) |

## Phase 9. Post hoc slot-order tests (exploratory)

| # | Run ID / notebook | Date | What it tested | Models | dtype | Hours | Result | PREREG |
|---|---|---|---|---|---|---|---|---|
| 54 | SO1 (`notebook_SO1_slot_order`, script `slot_order.py`) | 2026-12-20 20:57 UTC (2026-12-21 02:27 at +05:30) | Is the role error tied to the order of the answer slots? Cell A re-run, S1 (minute only) and S2 ("M minutes past H"), 432 keys each, text only. | Q3B, I2B, G4B | Q3B fp16, I2B bf16, G4B bf16 | 0.38 (Q3B 9.7 min, I2B 10.5, G4B 2.2: failed its smoke gate, S2 parsed 4 of 10) | **NOT INTERPRETABLE**: S2 parsed 75.5% (Q3B) and 67.1% (I2B), below the 80% bar; Gemma skipped. S1 descriptive only: role errors 90 (A 42) and 137 (A 117). A re-run string-identical to the stored cell A (432/432 for Q3B and I2B). | pre #66 (fifty-second) and its amendment (#67, smoke gate >= 5 of 10); result recorded in #68 item 1 |
| 55 | SO2 (`notebook_SO2_slot_order_json`, script `slot_order_json.py`) | 2026-12-21 04:40 UTC | Same question with JSON answers: cell A re-run, S2b (minute first) and S3 (hour first), 432 keys each, text only. | Q3B, I2B, G4B | Q3B fp16, I2B bf16, G4B bf16 | 1.32 (Q3B 23.4 min, I2B 18.2, G4B 37.3) | **MIXED** by the rule. Role errors (of 390), A / S2b / S3: Q3B 42 / 10 / 20 (23.8%, 47.6% of A), I2B 117 / 33 / 41 (28.2%, 35.0%), G4B 143 / 44 / 52 (30.8%, 36.4%). All cells parsed >= 88.9%; A re-run string-identical to the stored cell A (432/432) for all three; requested key order 100%. | pre #68 (fifty-third); result #69 (fifty-fourth) |

## Phase 10. Exploratory follow-up tests (pre-registered exploratory)

| # | Run ID / notebook | Date | What it tested | Models | dtype | Hours | Result | PREREG |
|---|---|---|---|---|---|---|---|---|
| 56 | SO4 (`notebook_SO4_lm_block`, script `lm_block_test.py`) | 2026-12-28 23:32 UTC | Attention block on the text-only language models. | Qwen2.5-3B-Instruct, Qwen2.5-3B | fp16 | 0.58 | Instruct supported for both rules; base not supported for both. | pre #71 (fifty-sixth); result #75 (sixtieth) |
| 57 | SO5 (`notebook_SO5_paraphrase`, script `paraphrase_test.py`) | 2026-12-28 23:32 UTC | Four paraphrases of the cell A sentence, both orders. | Q3B, I2B, G4B | Q3B fp16, I2B bf16, G4B bf16 | 0.65 | Not shown to be robust to wording. | pre #72; result #75 |
| 58 | SO6A (`notebook_SO6A`, script `random_draws_test.py`) | 2026-12-28 23:36 UTC | Ten random-block draws per key, all layers and window. | G4B | bf16 | 4.26 | Criterion met in both parts; 0 of 20 draws reach the real block. | pre #73; result #75 |
| 59 | SO6B (`notebook_SO6B`, script `random_draws_test.py`) | 2026-12-28 23:36 UTC | Same. | Q3B, I2B | Q3B fp16; I2B fp16 (all layers), bf16 (window) | 2.19 | Met in 3 of 4 pairs; not met for I2B all layers (+3.22 points); 0 of 40 draws reach the real block. | pre #73; result #75 |
| 60 | SO3 (`notebook_SO3_recency`, script `recency_test.py`) | 2026-12-29 12:17 UTC | Recency: a room number as the last number mentioned. | Q3B, I2B, G4B | Q3B fp16, I2B bf16, G4B bf16 | 0.86 | MIXED. No model supports the recency account. | pre #70 (fifty-fifth); result #75 |
| 61 | SO7 (`notebook_SO7_wording`, script `wording_test.py`) | 2026-12-29 13:02 UTC | Which words of the cell A sentence make the role error common. | Q3B, I2B, G4B | Q3B fp16, I2B bf16, G4B bf16 | 0.78 | Number phrase account not shown (0 of 3). | pre #74 (fifty-ninth); result #75 |

**Start order.** `#` 1-61 is the order of the start times in the Date column. Two positions are uncertain: #6 (the Qwen-7B September runs have no archive of their own; they are first seen in `clock_replication.zip`) and #14 (the first D2 run has no folder; it ran before D2' because entry #4 quotes its numbers).

**Built, never run (no GPU time):**
- D3 (`notebook_D3_E3_rerun_no8b`): replaced by D3-IVL and D3-Q.
- F1b (E2, Qwen-7B) and F2 (E2, InternVL3-8B): not run (PREREG #12).
- BAT-5 and BAT-6 (battery blocks): QUALIFY list empty, so not run (PREREG #42).

**InternVL precision, all runs** (from the log lines; per-run table in `docs/HANDOVER_FACTS.md` section 2). fp16: A, B, C, D, D2', D3-IVL, D4, E, F1a, R1. bf16: R3, GE3dN, OG, BAT-1, BAT-3, FIN-1, FIN-3, FIN-4, LA1, LW1, WD1, WS2. The first D2 gate run has no archived log.

---

## GPU hours

Recorded hours are the sum of the STATUS `total wall time` values above, except run 53, whose hours are the sum of four per-model wall times (including model downloads; not a STATUS total). Runs 54 and 55 use their STATUS `total wall time` (0.38 h and 1.32 h). "Unknown" runs are counted separately and are not included in the sums.

| Phase | Runs | With hours recorded | Recorded hours | Runs with unknown hours |
|---|---|---|---|---|
| 1. Image seeing and reading | 11 | 3 (R1-R3) | 14.36 | 8 (all September runs) |
| 2. Text route | 12 | 11 | 25.59 | 1 (Qwen session of 2026-11-05) |
| 3. Mechanism | 12 | 11 | 26.91 | 1 (first D2 gate run) |
| 4. Generality | 5 | 5 | 12.93 | 0 |
| 5. Trigger tests | 5 | 5 | 6.35 | 0 |
| 6. Final tests | 2 | 2 | 3.67 | 0 |
| 7. Post hoc window-size sweep | 5 | 0 | none recorded | 5 (WS0-WS4, no STATUS file) |
| 8. Post hoc text-only models | 1 | 1 | 0.61 | 0 |
| 9. Post hoc slot-order tests | 2 | 2 | 1.70 (SO1 0.38, SO2 1.32) | 0 |
| 10. Exploratory follow-up tests | 6 | 6 | 9.32 (SO3 0.86, SO4 0.58, SO5 0.65, SO6A 4.26, SO6B 2.19, SO7 0.78) | 0 |
| **All** | **61** | **46** | **101.44 h** | **15** |

Notes:
- **Two measures of run time (checked 2026-12-05 against the 37 `STATUS.txt` and `status.json` files).** The Hours column and the totals here use `total wall time` (whole session). The sum of the per-step minutes is slightly smaller, 89.33 h over the same 37 runs. Some values in `FINDINGS.md` and `PREREG_MECHANISM.md` are the step sum: R1 2.87 (wall 2.90), R2 6.62 (6.65), R3 4.80 (4.81), G1 6.81 (6.88), G2a 4.39 (4.40), GE3d run 2 1.12 (1.13). Both are correct measures; cite the wall time.
- **Largest runs:** E (11.34 h), G1 (6.88 h), R2 (6.65 h).
- **Failed runs and steps are included.** D, D2', the G0 runs and GE3d run 1 are counted in full. Failed steps inside otherwise good runs also count, for example E's Q7B and I8B steps (8.3 min together).
- **The STATUS minutes are wall time of one session.** Some sessions ran at the same time (e.g. A and B both started on 2026-11-05 around 06:35 UTC; R1, R2 and R3 overlapped). The sum is therefore session-hours, not elapsed calendar time.

## How the project moved from phase to phase

The project began in September 2026 with one model, Qwen2.5-VL-3B, and asked whether it fails to see the clock: it read the time right only about 2% of the time, yet described the hands correctly and kept the minute angle linearly decodable, so seeing was not the main problem (a cross-model depth claim from that phase failed replication). In early November the question moved to the language side: text-only and conversion tests on Qwen and InternVL showed that the small models confuse the hour and minute even with no image, which became the pre-registered mechanism programme. The mechanism runs first hit gate failures, traced to a cross-device bug and to Qwen's built-in repetition penalty; after the switch to penalty 1.0 they showed that blocking the answer's attention to the hour token removes most errors in Qwen-3B (and in InternVL3-2B, whose random control was slightly too large). Gemma was added as a third family once it ran in bf16, and it gave the same E3d result (exploratory). Styled clocks and real photos checked the image side, and role isolation tied the effect to the answer slots in Qwen-3B and InternVL3-2B (not in Gemma-4B, whose random controls failed). The generality runs then looked for the same errors in other two-number tasks and found none, while flipping the clock prompt to hour-first removed most of them. That led to the trigger tests, where the error needed both the minute-first order and the hand-to-minute conversion; the look-alike test pointed to conversion, with the caveat that two models multiplied by 5 anyway. The final two runs confirmed the layer window on new prompts (LW1, 3 of 3) and showed that removing the shared "the number" wording from the hour clause does not remove most errors (WD1, not-wording account). After the final tests, a post hoc window-size sweep (Phase 7, exploratory; five runs with no recorded hours) tried windows of 1, 2, 4, 6 and 8 layers on Qwen-3B, InternVL3-2B and Gemma-4B. A last post hoc run (Phase 8, exploratory; 0.61 h) gave the same two clock prompts to the text-only Qwen2.5 language models: the 3B models and the 1.5B-Instruct model made the order-dependent role error, and the base 1.5B model gave no scorable answers. The slot-order runs (Phase 9) and the follow-up tests (Phase 10) then asked what the error depends on: the recency test came out mixed, the block worked in the Instruct language model and not in the base one, the paraphrases did not show robustness to wording, the ten random draws met the control criterion in 5 of 6 pairs, and the number phrase account was not shown.
