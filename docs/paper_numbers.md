# Paper numbers — clock-interp (facts only; 2026-12-06)

Every number the paper is expected to use, organised by paper section. Each row gives its **source file**, **run**, **dtype**, **denominator**, **definition** and **status**. Nothing here is new: the numbers are copied from the files named, and the figure tables (`results/paper_figs/`) are recomputed from the raw replies by `analysis/make_paper_figs.py`, which asserts that every recomputed count equals the reported count.

**Status codes.** `PR-n` = pre-registered in the n-th deviations entry of `PREREG_MECHANISM.md` (verdict entry given where one exists); `PR-§4` = the original pre-registration body (section 4, E3); `PH` = post hoc / exploratory, added after the data; `D` = descriptive, no prediction. "Exploratory" pre-registrations (written before the run but declared exploratory) are marked `PR-n (expl.)`.

**Run → dtype** (from the "Loading ... in" log lines; `docs/HANDOVER_FACTS.md` section 2): Qwen-3B and Qwen-7B are fp16 in every logged run. InternVL3-2B is **fp16** in A, D3-IVL (E3d), E, F1a, R1 and the headline conversion test, and **bf16** in OG, BAT, GE3dN, R3, FIN-1/3/4, LA1, LW1 and WD1. InternVL3-8B is fp16 except R3 and BAT-3 (bf16). Gemma-4B and Gemma-12B are bf16. Repetition penalty is 1.0 everywhere in the headline set; Qwen's checkpoint default of 1.05 is the sensitivity set. Exception: the September Qwen2.5-VL probe runs generated their final answers at 1.05 (sixty-first entry).

The section at the end, **"Numbers with two values"**, lists every quantity that appears with more than one value in `FINDINGS.md` or `docs/HANDOVER_FACTS.md`, and says which value to cite.

---

## 3. Setup

| Item | Value | Source | Status |
|---|---|---|---|
| Models | Qwen2.5-VL-3B / 7B-Instruct, InternVL3-2B / 8B-hf, Gemma-3-4B / 12B-it (3 families x 2 sizes; InternVL3 uses a Qwen2 LM backbone) | FINDINGS §1, §6 paper note | D |
| Decoder layers | Qwen-3B 36; Qwen-7B 28; InternVL3-2B 28; InternVL3-8B 28; Gemma-4B 34 (29 local + 5 global); Gemma-12B 48 (device map `language_model.layers.0`-`47` in `match_G2a_results/results/gemma-3-12b-it/run_config.json`; no mechanism run) | `results/mech_e1/<model>/verify.json` (`n_layers`); `results/lw1/<model>/lw1_run_config.json`; FINDINGS §9 (G12a) | D |
| Decoding | greedy; `repetition_penalty` 1.0; text / conversion cap 32 tokens (Gemma-12B 256, InternVL3-8B 128; Gemma-4B 128 = sensitivity); describe cap 120; E3d / LW1 blocked generation without KV cache, at most 24 new tokens, stop at the first HH:MM | HANDOVER §2; P 2026-11-06 fourth entry; PR-29 item 2; PR-39 item 3 | PR |
| Cell A prompt (the "b2" prompt) | "The long minute hand is pointing at the number N, and the short hour hand is pointing at the number H. What time does the clock show? Answer only in HH:MM format." (preceded by one of 3 lead-ins) | `final_round.clock_prompt("A", …)` = `conversion_test.prompt_for`; `docs/generality_table.md` §2 | PR-29 |
| Keys | 432 = N 1-12 x H 1-12 x 3 lead-ins (every clock text cell, E3d, LW1, WD1) | PR-29 item 2; PR-39 item 2; PR-40 item 2 | PR |
| Truth | minute = (N mod 12) x 5, hour = H | PR-29 item 3 | PR |
| Exclusion, F1 / LW1 / WD1 RB | keys with N = H (mod 12) or H = (N mod 12) x 5: **42 excluded, 390 scored** | PR-29 item 3 | PR |
| Exclusion, LA1 E / F | keys with M = H: **36 excluded, 396 scored** | PR-32 item 5 | PR |
| Exclusion, pre-registered `leak` label (E0, E3d, role isolation) | none: all 432 keys | PR-§4 | PR |
| Images | 500 behaviour clocks (`data/`), 480 describe clocks (`data_positions/`), 480 probe clocks (`data_balanced/`), 500 real photos (TickTockVQA test, CC BY 4.0; evaluation only, never redistributed) | FINDINGS §1, §7, §13 | D |
| Deviations log | **76 dated entries** (2026-11-05 to 2026-12-29); the latest ordinal label is **"sixty-first entry"**. The 76 includes the amendment block of the fifty-second entry (it says it is "not counted", but its line starts `**2026-`; without it, 75) | `PREREG_MECHANISM.md` (count of lines starting `**2026-…`) | D |
| Compute, all runs | **61 Kaggle GPU runs** (2026-09-20 to 2026-12-29); **101.44 session-hours recorded** (sum of STATUS `total wall time`, one session each, 2 x T4 where recorded, not multiplied by GPU count; run 53, 0.61 h, is the sum of four per-model wall times, not a STATUS total; runs 54-61 are STATUS totals); 15 runs with no recorded duration | `docs/run_history.md` "GPU hours" | D |
| Compute, before the pre-registration | 12 runs (September Steps 1-4 on Qwen: runs 1-8; Qwen text-only / conversion session 2026-11-05: run 9; notebooks A, B, C: runs 10-12); **3.87 h recorded** (A 1.07, B 1.26, C 1.54); 9 of the 12 with no recorded duration | `docs/run_history.md` | D |
| Compute, after the pre-registration | 49 runs (notebook D on 2026-11-05 onward); **97.57 h recorded**; 6 runs with no recorded duration (the first D2 gate run and the five window-sweep runs WS0-WS4, which have no STATUS file) | `docs/run_history.md` | D |
| Compute by phase (recorded hours) | image seeing / reading 14.36 (R1-R3 only; 8 September runs unknown); text route 25.59; mechanism 26.91; generality 12.93; trigger tests 6.35; final tests 3.67; window-size sweep none recorded (5 runs); post hoc text-only models 0.61; post hoc slot-order tests 1.70 (SO1 0.38, SO2 1.32); exploratory follow-up tests 9.32 (SO3 0.86, SO4 0.58, SO5 0.65, SO6A 4.26, SO6B 2.19, SO7 0.78) | `docs/run_history.md` | D |

**Which deviations count to cite.**
- **The counts.** `PREREG_MECHANISM.md` has **76 dated entries**: lines starting `**2026-` in its deviations log, checkable with `grep -c '^\*\*2026-' PREREG_MECHANISM.md`. The `docs/HANDOVER_FACTS.md` section 7 table has **76 rows**, one per entry, in file order. The 76 includes the amendment block of the fifty-second entry (row 67); that block says "not counted as a separate dated entry", so the fifty-second and fifty-third entries label themselves the 66th and 67th, and the fifty-fourth entry explains the difference. Counting entries only gives 75.
- **Why another number appears.** The two counts are the same. The number that differs is the ordinal in the newest label, "sixty-first entry". The ordinals restart each day in the early entries and only run continuously from the fifth entry (2026-11-09), so they are not a count.
- **Why there is no "M of them are deviations" figure.** The entry headers do not use one consistent type label: 38 header labels say PRE-RUN and 17 say POST-RUN (one says both; counted by script on 2026-12-29, replacing the earlier figures 25 and 17), and the rest say BUILD, DECISION, APPROVAL, RESULTS, CORRECTION, FACTS or POST-HOC. A split by type would need judgement and would not be checkable by a reviewer.
- **Sentence for the paper:** "The pre-registration (2026-11-05) has an append-only deviations log with 76 dated entries (2026-11-05 to 2026-12-29), recording every later decision, pre-registration of a new test, build fact, result and correction."
- **Sentence for the paper (compute; `docs/run_history.md` "GPU hours"):** "All experiments ran in 61 Kaggle GPU sessions (Tesla T4; two T4s per session where recorded), 2026-09-20 to 2026-12-29. The 46 sessions with a recorded duration add up to 101.44 session-hours (wall time of one session each, not multiplied by the number of GPUs; one session, 0.61 h, is the sum of four per-model wall times from the Kaggle log). Fifteen sessions (the eight September runs, one November session, the first D2 gate run and the five window-sweep runs) have no recorded duration, so the true total is higher."

**What ran before the pre-registration existed (exploratory, no pre-registered rule).** `PREREG_MECHANISM.md` was written on 2026-11-05. Its section 0 discloses what was already known, and notebook D, that afternoon, is the first run under it.
- **Before it (12 runs):**
  - the whole September phase on Qwen2.5-VL-3B/7B: behaviour, describe, probe, activation patching and steering, the depth-claim replication and head patching;
  - the Qwen text-only and conversion session of 2026-11-05, at repetition penalty 1.05;
  - notebooks A (InternVL3-2B), B (InternVL3-8B) and C (InternVL3-8B 64-token re-run, InternVL3-2B probe).
- **Consequences for the paper:**
  - The probe numbers (Qwen-3B R² 0.94 and 95.2%), the patching results and the failed depth replication are exploratory. So is the observation that started the text route (two-hand prompt worse than single-hand).
  - The headline baselines (behaviour, describe, text-only, conversion) for Qwen were re-generated at rp 1.0 in notebook Q, after the pre-registration. They are descriptive (E0), with no prediction.
  - The InternVL headline files still come from A and B.
  - The Gemma probe (G1) also has no pre-registered rule.

**Which tests were pre-registered** (written before the run; entry `#` as in `docs/HANDOVER_FACTS.md` section 7):
- **Confirmatory (original body, section 2 rules, Holm over {Qwen-3B, InternVL3-2B, Qwen-7B} for E3d):**
  - E3a-f (section 4): E3d verdicts Qwen-3B supported, InternVL3-2B not supported, Qwen-7B not supported; E3e Qwen-3B mixed; E3b and E3c as in §7.
  - E1 (section 5): InternVL3-2B machinery invalid, so exploratory only; Qwen-7B and InternVL3-8B not evaluated.
  - E2 (section 6): F1a rule not supported; F1b and F2 not run.
  - Gates G1-G13 and their later amendments: #1, #3, #4, #6.
- **Pre-registered outside the original E0-E3 scope:**
  - experiment R, P1-P6 (#23, ninth entry);
  - the Gemma G1b 128-token rule (#20) and G2a cap rule (#22).
- **Pre-registered and declared exploratory in the entry:**
  - Gemma-4B E3d minimal (#24, gates amended #28);
  - Gemma-4B reverse control (#32);
  - role isolation (#33);
  - order and generality, OG (#37);
  - the role-binding battery (#39);
  - final round F1 / F2 / blocks / D-1 / D-2 / part 5 (#43);
  - LA1 (#46);
  - LW1 (#53);
  - WD1 (#54).
- **Post hoc, not pre-registered:**
  - the error split into full swaps and one-way leaks;
  - the whole-time reading of the E3d gain (#48 correction);
  - the convert-anyway counts (#50 caveat, #51);
  - the wording-confound note (#51);
  - the mechanism inventory and block-minus-random contrasts (#52);
  - the Gemma discovery-window description beyond the rule's output;
  - all descriptive extras in the LW1 and WD1 reports.

## 4. Probes and image reading

**Minute-hand probe, 12-way accuracy.** All columns, including "Final answers with right minute", are of 480 clocks (`data_balanced/`), chance 8.3%, layer chosen by maximum R², exploratory (no pre-registered rule).

| Model (run, dtype) | Last token (layer) | Mean-pooled image tokens (layer) | Vision encoder | Shuffled-label control (last token) | Final answers with right minute |
|---|---|---|---|---|---|
| Qwen-3B (September probe run, before the pre-registration; dtype not logged; final answers at repetition penalty 1.05) | 95.2% (21) | 95.8% (11) | 96.0% | 7.3% | 2.5% |
| Qwen-7B (September run; dtype not logged; final answers at repetition penalty 1.05) | 94.8% (22) | 99.0% (14) | 97.3% | 7.9% | 17.1% |
| InternVL3-2B (notebook C; fp16) | 92.9% (2) | 97.3% (10) | 96.2% | 7.5% | 10.2% |
| Gemma-4B (G1; bf16) | 88.5% (15) | 96.7% (1) | 95.0% | 7.3% | 4.0% |

**Sources.** Each model's `summary.txt`:
- `probe_output/probe_results/summary.txt` (Qwen-3B);
- `qwen_prior/probe_output/probe_results/qwen2.5-vl-7b/summary.txt`;
- `internvl3_rerun_probe_results/probe_output/probe_results/internvl3-2b/summary.txt`;
- `probe_output/probe_results/gemma-3-4b-it/summary.txt`.

"Best layer per representation x hand" is chosen by maximum R² (`probe.py`, `r2.idxmax()`), and the accuracy is reported at that layer. FINDINGS reports only Gemma-4B and Qwen-3B; Qwen-7B and InternVL3-2B are not summarised there.

**Note (R², not for the main text).** Circular-regression R² at the same layers, last token / mean-pooled / vision encoder:

| Model | R² |
|---|---|
| Qwen-3B | 0.94 / 0.97 / 0.96 |
| Qwen-7B | 0.97 / 0.98 / 0.97 |
| InternVL3-2B | 0.94 / 0.98 / 0.98 |
| Gemma-4B | 0.81 / 0.96 / 0.96 |

The Qwen-3B README quotes R² 0.94 (layer 21), 0.88 at layer 36 and ≈ 0 at layer 0, from `probe_output/probe_results/per_layer_results.csv`.

| Number | Value | Source / run / dtype / n | Definition | Status |
|---|---|---|---|---|
| Final answers with the right minute, Gemma-4B | 4.0% (19 of 480 images) | FINDINGS §7 | | D |
| Exact HH:MM, synthetic (500) | Qwen-3B 1.8%, Qwen-7B 12.6%, InternVL3-2B 8.8%, InternVL3-8B 9.8%, Gemma-4B 0.4%, Gemma-12B 2.8% | FINDINGS §1 row "Image behaviour"; runs A / B / Q / G1 / G2b | exact match | D |
| Exact HH:MM, real photos (500) | Qwen-3B 0.4%, Qwen-7B 3.6%, InternVL3-2B 1.4%, InternVL3-8B 2.8%, Gemma-4B 0.8% (Gemma-12B not run); hour 10.2 / 17.6 / 12.4 / 16.0 / 12.6%; minute 5.0 / 10.2 / 4.2 / 8.0 / 2.4% | FINDINGS §13; R3 (InternVL bf16) | chance: exact 0.14%, hour 8.3%, minute 1.7% | PR-9 (P6: **not supported**) |
| Synthetic hour / minute (500) | hour 26.2 / 69.4 / 57.8 / 63.2 / 22.4%; minute 2.4 / 16.2 / 11.4 / 11.2 / 2.2% (same model order, Gemma-12B 35.6 / 5.4%) | FINDINGS §13, §9 | | D |
| Styled clocks, exact (P1) | 0.2-5.4% in all 7 cells (500 images per cell) | FINDINGS §13; R1, R2 | | PR-9 (P1 supported) |
| Swap + leak share of image errors, behaviour (500; ±3 min) | Qwen-3B 35 / 491 = 7.1%; Qwen-7B 37 / 437 = 8.5%; InternVL3-2B 57 / 456 = 12.5%; InternVL3-8B 76 / 451 = 16.9%; Gemma-4B 30 / 498 = 6.0%; Gemma-12B 69 / 486 = 14.2% (shares of errors; the permutation test below is on shares of all images) | `results/mechanism_E0/image_role_errors_report.txt`; FINDINGS §22 | errors = 500 − correct (incl. unparsed) | PR-29 / PR-30 (part 5, descriptive) |
| Swaps + leaks TOGETHER vs permutation 95th percentile (PH, forty-eighth entry) | ±3 min: above for all 6 models in both image sets (behaviour, of 500: 6.0-15.2% vs p95 2.0-3.4%; describe, of 480: 4.2-31.3% vs p95 2.3-3.1%). Exact match: above in all behaviour cells; **not above for describe Qwen-3B (2 of 480 = 0.42%, p95 0.42%) and describe Qwen-7B (0 of 480, p95 0.62%)** | `results/stat_checks/image_total_percentile.csv` | share of all images; 1000 permutations, seed 0 | post hoc |
| Swap + leak share, describe final answers (480; ±3 min) | Qwen-3B 26 / 444 = 5.9%; Qwen-7B 45 / 237 = 19.0%; InternVL3-2B 95 / 319 = 29.8%; InternVL3-8B 51 / 259 = 19.7%; Gemma-4B 20 / 465 = 4.3%; Gemma-12B 150 / 379 = 39.6% | same | same | same |
| Wrong final answer given both hands described right | Qwen-3B **70.5%** (n=122), Qwen-7B 0.0% (243), InternVL3-2B 0.7% (144), InternVL3-8B 6.8% (234), Gemma-4B 63.0% (27), Gemma-12B 9.0% (111) | FINDINGS §1 (tolerant parse = primary, P sixth entry) | | D |

The ratios in the two share rows are computed here from the report's counts (swaps + leaks) / (500 − correct) and (480 − correct). FINDINGS §22 rounds them to "6-17%" and "4-40%".

## 5. Text route (text-only clock prompt, 432 keys; `results/<model>/conversion_test.csv`, condition text_only)

| | Qwen-3B | Qwen-7B | InternVL3-2B | InternVL3-8B | Gemma-4B | Gemma-12B |
|---|---|---|---|---|---|---|
| dtype / run | fp16 / Q | fp16 / Q | fp16 / A | fp16 / D (128-token re-run) | bf16 / G1 (32 tok) | bf16 / G2a (256 tok) |
| Minute accuracy (all 432; unparsed = wrong) | 64.4% | 97.9% | 49.8% | 97.9% | 32.4% (39.4% at 128 tok) | 92.4% |
| Role-binding errors, `leak` label (minute = 5(H mod 12)) | 40 | 6 | 117 | 2 | 132 | 16 |
| Full swaps (hour = N, minute = 5(H mod 12)) | 34 | 4 | 44 | 0 | 118 | 15 |
| One-way leaks (hour = H, minute = 5(H mod 12)) | 6 | 0 | 70 | 2 | 13 | 1 |
| Other hour slot | 0 | 2 | 3 | 0 | 1 | 0 |

Sources: FINDINGS §1, §14 and §15; `results/mechanism_E0/error_split.csv`. Status: D (E0). The `leak` label is pre-registered (PR-§4); the swap / leak split is post hoc (2026-11-14, FINDINGS §14). Whole-time accuracy of cell A (FIN-1/2 re-run): 63.4 / 96.5 / 49.1 / – / 27.5 / – % (HANDOVER 4a).

## 6. When: order, conversion and wording (`results/paper_figs/fig4_when_table.csv`)

RB = parsed answer whose minute slot is 5(H mod 12) or H, not the truth. Cells A-D, A″ and B″ use the F1 exclusion (390 scored keys); E and F use the M = H exclusion (396 scored keys). Runs: FIN-1 (Qwen-3B fp16, InternVL3-2B bf16, Qwen-7B fp16) and FIN-2 (Gemma-4B bf16); LA1 and WD1 use the same dtypes.

| Cell (wording); rows A-D and A″, B″ are role errors of 390 keys | Qwen-3B | InternVL3-2B | Gemma-4B | Qwen-7B (ref.) | Source / status |
|---|---|---|---|---|---|
| A minute first, "the number N", conversion | 42 | 117 | 143 | 6 | `results/final/<m>/final_clock.csv`; PR-29, verdict PR-31 |
| B hour first, "the number N" | 6 | 10 | 14 | 0 | same |
| C' minute first, "minute M" (M = 5N), primary no-conversion cell (% of A, both of 390) | 6 (14%) | 21 (18%) | 4 (3%) | 0 | same |
| D' hour first, "minute M" | 0 | 2 | 0 | 0 | same |
| C minute first, minimal wording (secondary; % of A, both of 390) | 5 (12%) | 5 (4%) | 9 (6%) | 1 | same |
| D hour first, minimal wording | 1 | 1 | 2 | 0 | same |
| E minute first, "minute N" (1-12 look-alike), no conversion: of **396** keys (pre-registered counts) | 10 | 51 | 23 | 0 | `results/lookalike/<m>/lookalike.csv`; PR-32, verdict PR-36 |
| E on the same **390** keys as A (% of A; post hoc, matched base) | 6 (14%) | 46 (39%) | 23 (16%) | 0 | same |
| F hour first, look-alike: of **396** keys | 3 | 7 | 0 | 0 | same |
| F on the same 390 keys as A (post hoc, matched base) | 2 | 4 | 0 | 0 | same |
| A″ = A with hour clause "at hour H" (% of A, both of 390) | 23 (55%) | 85 (73%) | 59 (41%) | 5 | `results/wd1/<m>/wd1.csv`; PR-40, verdict PR-42 |
| B″ = B with hour clause "at hour H" | 1 | 6 | 12 | 0 | same |
| Full swaps A / A″, of 390 (descriptive) | 35 / 16 | 44 / 10 | 129 / 46 | 4 / 3 | fig4 CSV; PR-40 item 9 |
| **Accuracy, not role errors:** minute accuracy of 432 keys: A / A″ / B / B″ | 64.4 / 72.0 / 85.2 / 91.4 | 49.5 / 54.9 / 75.7 / 78.9 | 32.4 / 55.6 / 52.1 / 57.2 | 97.9 / 98.1 / 99.1 / 100.0 | fig4 CSV; D |
| Parse rate of 432 keys, lowest cell | 99.8% (B″) | 99.5% (F) | 81.2% (C') | 100% | fig4 CSV |

**Verdicts with their thresholds** (scored only for small models with RB(A) ≥ 20, i.e. Qwen-3B, InternVL3-2B and Gemma-4B):

- **F1** (PR-29 item 4; verdict PR-31).
  - Rules:
    - *Interaction*: RB(C'), RB(B) and RB(D') are each ≤ 50% of RB(A).
    - *Order alone*: RB(C') ≥ 70% of RB(A).
    - *Mixed*: anything else.
  - Result: **interaction in all 3 small models.** The secondary C/D check gives the same verdict.
- **LA1** (PR-32 item 5; verdict PR-36).
  - Rules:
    - *Look-alike account*: RB(E) ≥ 50% of RB(A) in ≥ 2 of 3 models.
    - *Conversion account*: RB(E) ≤ 30% of RB(A) in ≥ 2 of 3 models.
    - *Mixed*: anything else.
  - Result: **CONVERSION ACCOUNT**. The pre-registered rule compares the 396-key count of E with the 390-key count of A (10/42, 51/117, 23/143 = 24% / 44% / 16%). On matched 390-key bases the ratios are 6/42, 46/117, 23/143 = **14% / 39% / 16%** (post hoc); the verdict is the same (two of three at or below 30%). **Cite the matched ratios, with the registered ones named as the rule's input.**
  - Caveat (descriptive): in E the models still multiplied the given minute by 5 on 305 / 257 / 45 / 142 of 396 keys (mod-60 count; the strict count is 274 / 234 / 44 / 109 of 363). So E removed the arithmetic only for Gemma-4B.
- **WD1** (PR-40 item 6; verdict PR-42).
  - Rules:
    - *Shared-wording account*: RB(A″) ≤ 30% of RB(A) in ≥ 2 of 3 models.
    - *Not-wording account*: RB(A″) ≥ 50% of RB(A) in ≥ 2 of 3 models.
    - *Mixed*: anything else.
  - Result: **NOT-WORDING ACCOUNT** (55% / 73% / 41%, both counts of 390). All three models were evaluable (parse ≥ 92.1%).

**Gemma-4B parse-rate sensitivity** (post hoc, forty-eighth entry; `results/stat_checks/gemma_parse_sensitivity.csv`). The error count is the same both ways; only the base changes. Reported numbers stay primary. LW1 discovery windows all parse 384 of 432 (342 scored), so their ranking is unchanged ([20,24): 34 = 8.7% of 390 or 9.9% of 342). No pre-registered verdict changes on the parsed base.

| Run | Cell | Parsed of 432 | Role errors | % of scored keys (unparsed = no error; the reported figure) | % of parsed scored keys |
|---|---|---|---|---|---|
| final | A | 384 | 143 | 36.7% of 390 | 41.8% of 342 |
| final | B | 385 | 14 | 3.6% of 390 | 4.1% of 344 |
| final | C | 407 | 9 | 2.3% of 390 | 2.5% of 367 |
| final | D | 432 | 2 | 0.5% of 390 | 0.5% of 390 |
| final | C' | 351 | 4 | 1.0% of 390 | 1.3% of 316 |
| final | D' | 422 | 0 | 0.0% of 390 | 0.0% of 381 |
| LA1 | E | 379 | 23 | 5.8% of 396 | 6.6% of 347 |
| LA1 | F | 430 | 0 | 0.0% of 396 | 0.0% of 394 |
| WD1 | A″ | 401 | 59 | 15.1% of 390 | 16.4% of 359 |
| WD1 | B″ | 398 | 12 | 3.1% of 390 | 3.4% of 357 |
| LW1 held-out | intact | 432 | 170 | 43.6% of 390 | 43.6% of 390 |
| LW1 held-out | H_all | 432 | 26 | 6.7% of 390 | 6.7% of 390 |
| LW1 held-out | H_win | 432 | 29 | 7.4% of 390 | 7.4% of 390 |
| LW1 held-out | rand_win | 432 | 171 | 43.8% of 390 | 43.8% of 390 |

**Wording confound (PR-37, post hoc, descriptive; quoted).** "Minute clause: A and B 'the long minute hand is pointing at the number N'; C', D', E, F 'the long minute hand is pointing at minute M' (C'/D': M = (N mod 12) x 5; E/F: M = N). Hour clause in every cell: 'the short hour hand is pointing at the number H'. ... Hence C' differs from A by 'the number N' -> 'minute M' (wording and value), not by the conversion alone ... A vs C' therefore changes the wording, the value range (1-12 vs 0-55) and the conversion together, for every model. The F1 and LA1 verdicts are unchanged."

PR-29 item 3 says "C' differs from A only in the conversion". **Do not repeat that sentence in the paper** (HANDOVER §9).

## 7. Why: causal tests (`results/paper_figs/fig3_causal_table.csv`)

**E3d: block the answer's minute-slot rows from attending to the hour-number tokens, all layers and all heads** (PR-§4). Rule: the `leak` count drops ≥ 30%, minute accuracy rises ≥ 4 points with a CI excluding 0, and the random-span control stays within 2 points. Sources: `results/mech_e3/<m>/e3d_summary.csv` and `e3d_prereg_verdict.json`. All 432 keys; CIs are the 95% percentile **cluster** bootstrap over the 144 (N, H) cells, paired per key, 10,000 resamples, seed 0 (`mech_e3._summarize_d` with `mech_lib.cluster_bootstrap_ci`; the stored summaries reproduce exactly, checked 2026-12-05; `analysis/reverse_control_table.py` uses the same numeric labels since 2026-12-05).

| Model (run, dtype); all of 432 keys unless marked | Leaks intact → H block (random) | Minute Δ [95% CI] | Random-span Δ | Verdict |
|---|---|---|---|---|
| Qwen-3B (D3-Q, fp16) | 40 → 13 (44) | +9.3 [+5.8, +13.0] (cluster bootstrap) | −0.9 | **supported** |
| InternVL3-2B (D3-IVL, fp16) | 117 → 28 (113) | +22.5 [+17.4, +27.5] (cluster bootstrap) | +3.0 | **not supported** (control > 2) |
| Gemma-4B (GE3d run 2, bf16) | 131 → 25 (137), of 432 | +21.3 [+16.0, +26.6] (cluster bootstrap), of 432; 384 parsed keys: +24.0 [+18.1, +29.8] (cluster bootstrap) | −1.4 (of 432); −1.6 (of 384) | supported (exploratory, outside Holm) |
| Qwen-7B (D3-Q, fp16; specificity) | 6 → 2 (5) | +1.4 [+0.5, +2.5] (cluster bootstrap) | 0.0 | not supported |

- **Holm over {3B, 2B, 7B}:** accuracy p 0.0003 / 0.0003 / 0.031; leaks 0.0003 / 0.0003 / 0.12. No verdict changes (`results/mech_e3/e3d_family_holm.csv`).
- **Whole-time gains of the H block:** +3.2 / +14.6 / −0.2 points (Qwen-3B 274 → 288, InternVL3-2B 212 → 275, Gemma-4B 118 → 117 of 432). FINDINGS and HANDOVER said +3.3 for Qwen-3B, a rounding mistake; corrected on 2026-11-28 (PR-43; see flag #5). The block repairs the MINUTE slot only (FINDINGS §15; PR-34 correction).
- **Reverse control (N_all, minute-number block).** Qwen-3B and InternVL3-2B: a pre-registered control of E3d (PR-§4, 2026-11-05: "destruction control: must collapse accuracy"); no numeric threshold, not part of the E3d verdict rule. Gemma-4B: pre-registered exploratory (eighteenth entry). Values:
  - Qwen-3B: leaks 40 → 144, minute −53.5 [−60.0, −46.8] (cluster bootstrap).
  - InternVL3-2B: leaks 117 → 270, minute −42.6 [−48.4, −37.0] (cluster bootstrap).
  - Gemma-4B: **not interpretable** (separate GE3dN run; V2 changed 39.8% of keys, bar 50%; PR-18, PR-21).
  - CIs are from `e3d_summary.csv` (same cluster bootstrap as above); see the two-values list for −53.5's other CI.

**Role isolation** (GE3dN; Qwen-3B fp16, InternVL3-2B bf16, Gemma-4B bf16; PR-19 (expl.), verdict PR-21). Cells: `mirror` = hour-slot rows cannot see N; `both` = each slot sees only its own number. Denominators are 432 / 432 / **384 parsed** keys. Source: `results/mech_e3_roleiso/<m>/roleiso_report.txt`, cluster bootstrap over (N, H), 10,000 resamples, seed 0. These role-isolation intervals (and the cluster values in flag #4) were computed with string cluster labels "N_H", so their draws are not the numeric-label draws used for E3d.

| | Qwen-3B (of 432) | InternVL3-2B (of 432) | Gemma-4B (**of 384 parsed**) |
|---|---|---|---|
| Full swaps intact → both | 34 → 1 | 42 → 0 | 118 → 3 |
| R-1 mirror hour-slot Δ | +10.2 [+6.2, +14.4] (cluster bootstrap) | +11.6 [+8.1, +15.5] (cluster bootstrap) | +30.2 [+24.5, +36.1] (cluster bootstrap) |
| R-2 both − intact, whole-time | +10.6 [+6.5, +14.8] (cluster bootstrap) | +21.1 [+16.0, +26.4] (cluster bootstrap) | +22.7 [+17.8, +27.8] (cluster bootstrap) |
| R-2 both − H_all, whole-time | +7.4 [+3.9, +11.1] (cluster bootstrap) | +7.2 [+4.2, +10.4] (cluster bootstrap) | +22.9 [+18.0, +28.1] (cluster bootstrap) |
| R-3 random_mirror / random_both, whole-time (bar ±2) | −1.2 / −1.2 | −1.6 / +0.5 | **−5.5 / −6.5** |
| R-4 correct hour slot kept (base: keys with a right hour slot with no block) | 98.4% (367 of 373) | 98.7% (370 of 375) | 96.7% (174 of 180) |
| Verdict | supported | supported | **not supported** (R-3) |

**Post-hoc block-minus-random contrasts** (PR-38, PH; `results/mech_e3/posthoc_control_adjusted.csv`). Same keys; 95% key bootstrap (10,000 resamples, seed 0), followed by the cluster bootstrap over the (N, H) pairs with numeric labels (post hoc, forty-eighth entry; `results/stat_checks/cluster_vs_key.csv`; the cluster values in the older file used string labels and differ slightly). No contrast changes whether its interval excludes 0.

| Contrast (points; swaps = count difference) | Qwen-3B | InternVL3-2B | Gemma-4B, 432 keys | Gemma-4B, 384 parsed keys | Qwen-7B |
|---|---|---|---|---|---|
| E3d H_all − random_all, minute accuracy | +10.2 [+7.2, +13.2] (key bootstrap); [+7.2, +13.4] (cluster bootstrap); n=432 | +19.4 [+15.0, +23.8] (key bootstrap); [+14.4, +24.5] (cluster bootstrap); n=432 | +22.7 [+18.1, +27.3] (key bootstrap); [+17.4, +28.0] (cluster bootstrap); n=432 | +25.5 [+20.6, +30.7] (key bootstrap); [+19.6, +31.5] (cluster bootstrap); n=384 | +1.4 [+0.5, +2.5] (key bootstrap); [+0.5, +2.5] (cluster bootstrap); n=432 |
| E3d H_all − random_all, whole-time accuracy | +4.2 [+2.1, +6.2] (key bootstrap); [+2.1, +6.5] (cluster bootstrap); n=432 | +11.6 [+7.6, +15.5] (key bootstrap); [+7.2, +16.4] (cluster bootstrap); n=432 | +0.9 [−1.4, +3.2] (key bootstrap); [−1.4, +3.2] (cluster bootstrap); n=432 | +1.0 [−1.6, +3.6] (key bootstrap); [−1.6, +3.7] (cluster bootstrap); n=384 | +0.5 [+0.0, +1.2] (key bootstrap); [+0.0, +1.2] (cluster bootstrap); n=432 |
| E3d H_all − random_all, swap count | −28 [−38, −18] (key bootstrap); [−40, −17] (cluster bootstrap); n=432 | −39 [−51, −28] (key bootstrap); [−50, −29] (cluster bootstrap); n=432 | −105 [−123, −87] (key bootstrap); [−125, −86] (cluster bootstrap); n=432 | −105 [−123, −88] (key bootstrap); [−124, −86] (cluster bootstrap); n=384 | −2 [−5, +0] (key bootstrap); [−5, +0] (cluster bootstrap); n=432 |
| E3d swaps, block vs random (counts) | 8 vs 36 (of 432) | 5 vs 44 (of 432) | 17 vs 122 (of 432) | 17 vs 122 (of 384) | 2 vs 4 (of 432) |
| Role isolation both − random_both, minute accuracy | +13.0 [+9.5, +16.4] (key bootstrap); [+9.3, +16.9] (cluster bootstrap); n=432 | +20.8 [+16.2, +25.5] (key bootstrap); [+15.5, +25.9] (cluster bootstrap); n=432 | +34.3 [+29.2, +39.4] (key bootstrap); [+28.7, +39.6] (cluster bootstrap); n=432 | +36.5 [+31.2, +41.9] (key bootstrap); [+30.3, +42.5] (cluster bootstrap); n=384 | not run |
| Role isolation both − random_both, whole-time accuracy | +11.8 [+8.3, +15.5] (key bootstrap); [+7.9, +15.7] (cluster bootstrap); n=432 | +20.6 [+16.0, +25.5] (key bootstrap); [+15.3, +25.7] (cluster bootstrap); n=432 | +28.0 [+23.4, +32.9] (key bootstrap); [+22.9, +32.9] (cluster bootstrap); n=432 | +29.2 [+24.0, +34.4] (key bootstrap); [+23.6, +34.7] (cluster bootstrap); n=384 | not run |
| Role isolation both − random_both, swap count | −37 [−49, −26] (key bootstrap); [−51, −24] (cluster bootstrap); n=432 | −41 [−54, −29] (key bootstrap); [−52, −30] (cluster bootstrap); n=432 | −99 [−117, −82] (key bootstrap); [−118, −80] (cluster bootstrap); n=432 | −98 [−115, −81] (key bootstrap); [−117, −79] (cluster bootstrap); n=384 | not run |
| Role isolation mirror − random_mirror, minute accuracy | +9.0 [+5.8, +12.3] (key bootstrap); [+5.8, +12.5] (cluster bootstrap); n=432 | +3.9 [+0.7, +7.4] (key bootstrap); [+0.5, +7.4] (cluster bootstrap); n=432 | +20.8 [+16.2, +25.5] (key bootstrap); [+15.5, +26.2] (cluster bootstrap); n=432 | +21.6 [+16.4, +26.8] (key bootstrap); [+15.8, +27.5] (cluster bootstrap); n=384 | not run |
| Role isolation mirror − random_mirror, whole-time accuracy | +7.9 [+4.6, +11.3] (key bootstrap); [+4.4, +11.6] (cluster bootstrap); n=432 | +4.4 [+0.9, +8.1] (key bootstrap); [+0.9, +7.9] (cluster bootstrap); n=432 | +21.1 [+16.9, +25.5] (key bootstrap); [+16.0, +26.2] (cluster bootstrap); n=432 | +21.6 [+16.9, +26.3] (key bootstrap); [+16.2, +27.1] (cluster bootstrap); n=384 | not run |
| Role isolation mirror − random_mirror, swap count | −37 [−49, −26] (key bootstrap); [−51, −24] (cluster bootstrap); n=432 | −40 [−52, −29] (key bootstrap); [−51, −30] (cluster bootstrap); n=432 | −83 [−101, −66] (key bootstrap); [−100, −66] (cluster bootstrap); n=432 | −82 [−99, −65] (key bootstrap); [−100, −65] (cluster bootstrap); n=384 | not run |

All interventions act on **all heads** (the additive mask's head dimension is broadcast). There is no head-level result (FINDINGS §26).

## 8. Where: layer windows (`results/paper_figs/fig2_layer_windows.csv`)

**LW1** (PR-39 (expl.), verdict PR-41). Held-out prompts are cell A with 3 new lead-ins: 432 keys, 390 scored for RB; minute accuracy is over 432. Source: `results/lw1/lw1_report.txt`. Run LW1: Qwen-3B fp16, InternVL3-2B bf16, Gemma-4B bf16. Windows are 0-based and half-open.

| | Qwen-3B [24,28) of 36 | InternVL3-2B [20,24) of 28 | Gemma-4B [20,24) of 34 |
|---|---|---|---|
| Window origin | E3d sweep (fixed in PR-39) | E3d sweep (fp16; fixed in PR-39) | LW1 discovery on original prompts |
| Role errors, **of 390**: intact / H_all / H_win / rand_win | 49 / 18 / 16 / 49 | 110 / 33 / 43 / 109 | 170 / 26 / 29 / 171 |
| (a) (role errors, of 390) RB_intact − RB_win vs 0.5 x (RB_intact − RB_all); share | 33 vs 15.5; 106% | 67 vs 38.5; 87% | 141 vs 72.0; 98% |
| (b) minute accuracy (**of 432**) H_win − rand_win | +5.3 [+2.8, +7.9] (key bootstrap); [+2.3, +8.6] (cluster bootstrap); n=432 | +15.3 [+11.3, +19.4] (key bootstrap); [+9.7, +21.1] (cluster bootstrap); n=432 | +26.9 [+22.0, +31.7] (key bootstrap); [+21.3, +32.2] (cluster bootstrap); n=432 |
| minute accuracy (of 432) rand_win − intact | −0.2 [−1.2, +0.5] (key bootstrap); [−1.2, +0.5] (cluster bootstrap); n=432 | −0.5 [−1.6, +0.7] (key bootstrap); [−1.4, +0.5] (cluster bootstrap); n=432 | +0.2 [−0.5, +1.2] (key bootstrap); [−0.5, +0.9] (cluster bootstrap); n=432 |
| minute accuracy (of 432) H_win − H_all (descriptive) | −2.1 [−3.9, −0.5] (key bootstrap); [−3.9, −0.2] (cluster bootstrap); n=432 | −2.3 [−4.9, +0.2] (key bootstrap); [−5.1, +0.5] (cluster bootstrap); n=432 | −3.9 [−7.4, −0.5] (key bootstrap); [−7.9, −0.2] (cluster bootstrap); n=432 |
| (c) minute accuracy (of 432) rand_win − intact (bar ±2.0) | −0.2 | −0.5 | +0.2 |
| Minute accuracy %, of 432: intact / H_all / H_win / rand_win | 64.4 / 71.5 / 69.4 / 64.1 | 51.6 / 68.8 / 66.4 / 51.2 | 34.3 / 65.3 / 61.3 / 34.5 |
| Whole-time correct, of 432: intact / H_all / H_win / rand_win (`results/lw1/<model>/lw1_heldout.csv`) | 274 / 289 / 285 / 273 | 214 / 278 / 271 / 212 | 136 / 138 / 139 / 136 |
| Verdict (pre-registered key bootstrap) | supported | supported | supported |

Whole-time change, H_win - intact (points of 432, computed from counts): +2.5 / +13.2 / +0.7; H_all - intact: +3.5 / +14.8 / +0.5. Descriptive; the band, like the all-layer block, repairs the minute slot only.

Summary as pre-registered: **3 of 3 supported, "the window localisation replicates on held-out prompts"**.

**Gemma-4B discovery** (original prompts, role errors **of 390** per window, F1 definition; `results/lw1/gemma-3-4b-it/lw1_discovery.csv`): [0,4) 143, [4,8) 143, [8,12) 145, [12,16) 143, [16,20) 125, **[20,24) 34**, [24,28) 131, [28,32) 142, [32,34) 141. The rule is fewest RB, ties to the earliest window; it was applied by the code before the confirmation cells (PR-39 item 4).

**Original E3d window sweeps** (`results/mech_e3/<m>/e3d_summary.csv`; `leak` label, **of 432**, a different definition from the discovery counts above; the F1-definition rows **of 390** (post hoc, from `e3d_knockout.csv`) are the ones comparable with them; status PH as localisation, since the pre-registered rule is all-layer only):

| Window | 0-4 | 4-8 | 8-12 | 12-16 | 16-20 | 20-24 | 24-28 | 28-32 | 32-36 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen-3B leaks of 432 (intact 40) | 40 | 40 | 40 | 39 | 39 | 45 | **16** | 34 | 39 |
| Qwen-3B role errors of 390 (intact 42) | 42 | 42 | 42 | 41 | 41 | 45 | **16** | 34 | 40 |
| Qwen-3B minute % of 432 (intact 64.4) | 64.4 | 64.4 | 64.4 | 64.6 | 64.1 | 66.0 | **70.6** | 65.5 | 65.0 |
| InternVL3-2B leaks of 432 (intact 117) | 117 | 117 | 117 | 119 | 87 | **37** | 116 | – | – |
| InternVL3-2B role errors of 390 (intact 117) | 117 | 117 | 117 | 119 | 87 | **37** | 116 | – | – |
| InternVL3-2B minute % of 432 (intact 49.8) | 49.8 | 49.8 | 49.5 | 49.3 | 57.4 | **69.4** | 49.8 | – | – |

Cumulative "layer k to end" blocks (same file; `leak` counts and minute accuracy of 432):
- **Qwen-3B:** 4- to 20-end give 12-13 leaks; 24-end 13 (71.1%); 28-end 32 (65.7%); 32-end 39.
- **InternVL3-2B:** 4- to 16-end give 28-29 leaks; 20-end 37 (69.0%); 24-end 116.

Gemma-4B and Qwen-7B have no E3d window sweep; Gemma-4B's windows come from LW1.

### Window sweep pilot result (post hoc, exploratory; forty-fifth to forty-seventh entries; run on Kaggle, T4 x2, 2026-12-05 21:28 UTC)

Qwen-3B only, 432 held-out keys, 4 cells (no block, H_all, H_win [24,28), rand_win). **A timing and code check: no window-size result.** Source: `results/window_sweep/qwen2.5-vl-3b/`; `analysis/check_window_pilot.py`; log `match_WS0_results/logs/ws0_q3b_pilot.log`.

- Gates: G15 pass; smoke pass (5 of 5 parsed). float16.
- Identical replies (string match, of 1728): reuse vs stored LW1 1728; no reuse vs stored 1728; reuse vs no reuse 1728. Blocked positions identical to LW1. **Prefix reuse is allowed.** No reply ended inside the shared prefix (mean 3 tokens), so that code path was not exercised on this model.
- Seconds per key, mean of the 4 cells: 0.331 without reuse; 0.144 with reuse, prefix not counted; prefix 0.192 s once per key.

| Cell | Without reuse | With reuse (prefix not counted) |
|---|---|---|
| no block | 0.319 | 0.128 |
| H_all | 0.360 | 0.182 |
| H_win | 0.323 | 0.132 |
| rand_win | 0.323 | 0.132 |

- **Saving (forty-seventh entry; full-sweep projection, 84 discovery windows + 11 held-out passes, prefix once per key): 55.4%.** Pilot only (prefix spread over 4 cells; decides nothing): 42.1%.

| Projected session-hours (model loading not counted) | Windows | Hours |
|---|---|---|
| Qwen-3B | 84 | 1.7 |
| InternVL3-2B | 64 | 1.9 |
| Gemma-4B, all stride-2 starts | 79 | 8.7 |
| Total, Gemma all starts | | 12.2 |
| Gemma-4B, starts 14-28 | 39 | 4.7 |
| **Total under the Gemma rule** | | **8.2** |

InternVL3-2B and Gemma-4B hours are scaled from LW1 timings with the Qwen ratio (an assumption, not a measurement).

- **Gemma rule:** triggered by the total (12.2 h > 8 h), not by the saving (55.4% >= 40%). Gemma-4B runs only starts 14-28 (with start + k <= 34).
- **Stop rule:** 8.2 h <= 20 h, so the sweep is not dropped. (The full sweep was run afterwards; results in the next section.)

### Post hoc window-size sweep: results (exploratory; forty-fifth to forty-seventh, fiftieth entries; run on Kaggle WS1-WS4, T4 x2, 2026-12-05 / 2026-12-06)

**Post hoc, exploratory.** Window sizes k = 1, 2, 4, 6, 8, stride 2; the window position per k is chosen on the discovery prompts (original prompts; fewest role errors, ties to the earliest start); the numbers below are on the 432 held-out keys (LW1 lead-ins), role errors of 390 scored keys, minute accuracy and damage / repaired of all 432. Random words = the same window with the random-words control (`lw1.rand_positions`). Damage = keys right without the block and wrong with it; repaired = wrong without, right with. Gemma-3-4B ran starts 14-28 only (forty-sixth entry), so its "best" is the best within that range.

- **Match rule (fiftieth entry; at least 411 of 432 first-run no-block replies string-identical to stored LW1):** Qwen-3B 432/432, InternVL3-2B 432/432, Gemma-3-4B 432/432; the sweep is used for all three. Gemma parts WS3 and WS4: both present, no-block replies identical across the parts 432/432. Gates: G15 pass and smoke 5 of 5 in all four runs.
- Where the best 4-layer window equals the stored LW1 band, the k=4 window and k=4 random-words replies are string-identical to the stored LW1 replies (InternVL3-2B and Gemma-3-4B 432/432 each). For Qwen-3B the best 4-layer window [26,30) differs from the LW1 band [24,28), so no such check applies.
- Sources: `results/window_sweep/<model>/sweep_{discovery,heldout}{,_replies}.csv`; report `results/window_sweep/sweep_report_output.txt`; raw parts and logs `results/window_sweep_parts/`; script `analysis/window_sweep_report.py`; figure `results/paper_figs/fig_window_sweep.{png,csv}`.

| Model | k | Chosen layers | Discovery role errors | Held-out role errors | Share removed | Minute acc | Damage | Repaired | Random words: role errors / share removed / minute acc / damage |
|---|---|---|---|---|---|---|---|---|---|
| Qwen-3B (no block: 49 role errors, 64.4%) | 1 | [26,27) | 33 | 36 | 26.5% | 66.9% | 0 | 11 | 49 / 0.0% / 63.7% / 3 |
| | 2 | [26,28) | 15 | 20 | 59.2% | 68.5% | 2 | 20 | 49 / 0.0% / 64.1% / 1 |
| | 4 | [26,30) | 15 | 18 | 63.3% | 68.1% | 3 | 19 | 49 / 0.0% / 63.7% / 3 |
| | 6 | [26,32) | 14 | 16 | 67.3% | 69.4% | 6 | 28 | 50 / -2.0% / 63.4% / 4 |
| | 8 | [24,32) | 13 | 19 | 61.2% | 69.7% | 10 | 33 | 48 / 2.0% / 63.7% / 3 |
| InternVL3-2B (no block: 110, 51.6%) | 1 | [22,23) | 44 | 51 | 53.6% | 66.2% | 9 | 72 | 110 / 0.0% / 51.6% / 1 |
| | 2 | [22,24) | 45 | 51 | 53.6% | 66.2% | 9 | 72 | 109 / 0.9% / 51.6% / 2 |
| | 4 | [20,24) | 37 | 43 | 60.9% | 66.4% | 13 | 77 | 109 / 0.9% / 51.2% / 4 |
| | 6 | [18,24) | 34 | 41 | 62.7% | 68.1% | 11 | 82 | 106 / 3.6% / 52.1% / 4 |
| | 8 | [16,24) | 30 | 38 | 65.5% | 67.6% | 12 | 81 | 109 / 0.9% / 51.9% / 5 |
| Gemma-3-4B (no block: 170, 34.3%) | 1 | [20,21) | 99 | 125 | 26.5% | 41.9% | 1 | 34 | 171 / -0.6% / 34.3% / 1 |
| | 2 | [20,22) | 77 | 76 | 55.3% | 50.0% | 9 | 77 | 172 / -1.2% / 33.8% / 3 |
| | 4 | [20,24) | 34 | 29 | 82.9% | 61.3% | 12 | 129 | 171 / -0.6% / 34.5% / 1 |
| | 6 | [20,26) | 33 | 30 | 82.4% | 60.6% | 12 | 126 | 171 / -0.6% / 34.7% / 1 |
| | 8 | [16,24) | 28 | 30 | 82.4% | 63.2% | 13 | 138 | 175 / -2.9% / 32.4% / 10 |

- Best held-out 4-layer window against the LW1 band (held-out role errors removed): Qwen-3B sweep [26,30) 63.3% (18 left) vs LW1 band [24,28) 67.3% (16 left); InternVL3-2B [20,24) 60.9% = LW1 band; Gemma-3-4B [20,24) 82.9% = LW1 band.
- No intervals were computed for the sweep rows (no pre-registered computation); the table is point estimates.

## 9. Generality (`docs/generality_table.md`; `results/paper_figs/fig5_generality.csv`, transcribed)

Pointer: `docs/generality_table.md` gives every non-clock and generality test with its exact clauses, the design features (a) target first, (b) shared role-free phrase and (c) conversion, keys, parse rates, accuracy, role errors and verdicts.

Key numbers:
- **Order flip** (OG, PR-23 / PR-28; **all of 432 keys**, `leak` definition): full swaps 34 → 6, 44 → 0, 118 → 6; whole-time accuracy +21.3 / +24.1 / +21.8 points; **recency reading** for all 3 small models.
  - **Which order-flip number to use where** (minute-first → hour-first; Qwen-3B / InternVL3-2B / Gemma-4B / Qwen-7B):
    - *Order-flip claim and generality row (`fig5_generality.csv`):* the **OG run** (`results/order_generality/<m>/order_flip.csv`). Errors = `leak` label (minute = 5(H mod 12), not correct), all 432 keys. Hour-first errors **6 / 8 / 12 / 0**; full swaps 34 → 6, 44 → 0, 118 → 6; pre-registered OG rule (PR-23).
    - *2 x 2 table (`fig4_when_table.csv`, §6 cell B):* the **FIN run** (`results/final/<m>/final_clock.csv`). Errors = F1 RB (wrong minute equal to 5(H mod 12) or H), 390 scored keys. Cell B **6 / 10 / 14 / 0** (cell A 42 / 117 / 143 / 6). (On the `leak` definition of 432, FIN cell B is 6 / 8 / 12, the OG values for the small models: the two differ by definition.)
    - Never mix the two in one comparison.
- **Battery** (date, coordinates, scoreboard; PR-25 / PR-28):
  - swaps + leaks per task are 0-1 for Qwen-3B and Gemma-4B and 0-11 for InternVL3-2B, across 612-648 key-orders;
  - P-1 is not evaluable (floor) for all tasks;
  - battery verdict: "role errors were found only in clock-like tasks";
  - OG date prediction not supported (0 / 10 / 0 swaps of 648 key-orders vs 1).
- **Money and eggs** (F2; PR-29 / PR-31): not supported.
  - InternVL3-2B money (role errors of 272 scored keys of 288): RC 27 < RN 48, so reordering alone suffices.
  - Gemma-4B eggs: RC 2 (of 277 scored keys of 288).
  - 5 of 8 model x task runs were skipped by the smoke gate.
- **No non-clock test had all three features**:
  - date, coordinates and scoreboard slot-2-first have (a) only (scoreboard (b) partial);
  - money and eggs RC have (a) + (c).
- **Hour-first describe with images** (D-1, PR-29 / PR-31): RB of final answers 42 → 65, 72 → 64, 32 → 44 (each of 433 scored clocks of 480). Not supported. Gemma corrected 2026-12-29 from 30 → 34 (sixty-first entry); `results/final/final_round_report.txt` still shows the old pair.

## 10. Claim map and claim numbers (claim wording: `FINDINGS.md` section 29)

Model order: Qwen-3B / InternVL3-2B / Gemma-4B. Role error (RB) and exclusion as in §3 (390 scored keys). **[FIN]** = `results/final/<model>/final_clock.csv` (FIN-1 / FIN-2); **[LW1]** = `results/lw1/<model>/lw1_heldout.csv`. All computed from the raw replies, 2026-12-05.

| Clause | Test that supports it | Label (from the log) | Numbers |
|---|---|---|---|
| "often put the hour number into the minute slot" | cell A counts, text-only | **post hoc** (descriptive: no rule asks how often; the `leak` label itself is in the original plan, PR-§4) | RB 42 / 117 / 143 of 390 [FIN]; 49 / 110 / 170 of 390 [LW1] |
| "either by swapping ... or by copying the hour number" | error split | **post hoc** (split added 2026-11-14, FINDINGS §14) | tables below |
| "mainly when the minute is named first as a clock-face number" | F1, order x conversion 2 x 2 | **pre-registered exploratory** (twenty-ninth entry; verdict thirty-first) | A / B / C' / D' (each of 390): 42-6-6-0, 117-10-21-2, 143-14-4-0 [FIN] |
| "naming the hour first removes most of these role errors" | OG order flip; cell B of F1 | **pre-registered exploratory** (twenty-third and twenty-ninth entries) | A -> B table below, of 390 [FIN]; share removed, 95% cluster intervals (post hoc, forty-ninth entry): 66.7-100.0 / 83.5-98.1 / 84.3-95.4% (the OG test uses another definition and key set; its numbers are in §9 only) |
| "blocking ... in a narrow band of layers (one 4-layer window per model, fixed on the original prompts before the held-out test), removes 61-83% of role errors (point estimates per model; 95% cluster intervals span 48-89%; shares of the unblocked role errors on 390 scored keys of 432) ... on held-out prompts" | LW1 | **pre-registered exploratory** (thirty-ninth entry; results forty-first) | 67.3 / 60.9 / 82.9% (drop in role errors of 390) [LW1] |
| "a random block in the same band changes accuracy by at most 0.5 points" | LW1 criterion (c), bar 2.0 points | **pre-registered exploratory** (same); the 0.5 figure is descriptive | minute accuracy of 432 keys: -0.23 / -0.46 / +0.23; on the 390 role-error keys: -0.26 / -0.26 / +0.26; whole-time of 432: -0.23 / -0.46 / 0.00 [LW1] |

No clause rests on a confirmatory test. The nearest confirmatory result is all-layer E3d (§7): supported for Qwen-3B, not supported for InternVL3-2B; it does not test a band.

**Cluster-bootstrap intervals for the claim counts** (post hoc, exploratory; forty-ninth entry; `analysis/claim_intervals.py`, `results/stat_checks/claim_intervals.csv`). Cluster = the (N, H) pair, numeric labels; 130 clusters on 390 keys, 144 on 432; 10,000 resamples, seed 0. Descriptive: no threshold or verdict. **The claim's "61-83%" is a range of point values across models, not an interval:** for the band block the share-removed intervals reach 49.0-85.4% (Qwen-3B), 48.0-73.9% (InternVL3-2B) and 76.4-89.2% (Gemma-4B).

| Contrast | Measure (scored keys) | Model | Keys | Counts | Drop, points [95% CI] | Share removed [95% CI] | Resamples left out |
|---|---|---|---|---|---|---|---|
| Band block: LW1 held-out, no block → H_win | role errors | Qwen-3B | all scored, n=390 | 49 → 16 | 8.5 [5.1, 12.1] | 67.3% [49.0, 85.4] | 0 |
| Band block: LW1 held-out, no block → H_win | role errors | InternVL3-2B | all scored, n=390 | 110 → 43 | 17.2 [12.6, 22.1] | 60.9% [48.0, 73.9] | 0 |
| Band block: LW1 held-out, no block → H_win | role errors | Gemma-4B | all scored, n=390 | 170 → 29 | 36.2 [30.8, 41.8] | 82.9% [76.4, 89.2] | 0 |
| Band block: LW1 held-out, no block → H_win | role errors | Gemma-4B | parsed unblocked, n=390 | 170 → 29 | 36.2 [30.8, 41.8] | 82.9% [76.4, 89.2] | 0 |
| Hour first: final round, A → B | role errors | Qwen-3B | all scored, n=390 | 42 → 6 | 9.2 [5.6, 13.3] | 85.7% [66.7, 100.0] | 0 |
| Hour first: final round, A → B | role errors | InternVL3-2B | all scored, n=390 | 117 → 10 | 27.4 [22.3, 32.8] | 91.5% [83.5, 98.1] | 0 |
| Hour first: final round, A → B | role errors | Gemma-4B | all scored, n=390 | 143 → 14 | 33.1 [28.2, 37.9] | 90.2% [84.3, 95.4] | 0 |
| Hour first: final round, A → B | role errors | Gemma-4B | parsed unblocked, n=342 | 143 → 14 | 37.7 [32.3, 43.1] | 90.2% [84.3, 95.4] | 0 |
| E3d: no block → H_all (all layers) | role errors | Qwen-3B | all scored, n=390 | 42 → 13 | 7.4 [4.4, 10.8] | 69.0% [50.0, 88.5] | 0 |
| E3d: no block → H_all (all layers) | `leak` label | Qwen-3B | all scored, n=432 | 40 → 13 | 6.2 [3.5, 9.3] | 67.5% [47.4, 87.9] | 0 |
| E3d: no block → H_all (all layers) | role errors | InternVL3-2B | all scored, n=390 | 117 → 28 | 22.8 [18.7, 27.2] | 76.1% [65.5, 86.6] | 0 |
| E3d: no block → H_all (all layers) | `leak` label | InternVL3-2B | all scored, n=432 | 117 → 28 | 20.6 [16.9, 24.5] | 76.1% [65.8, 86.4] | 0 |
| E3d: no block → H_all (all layers) | role errors | Gemma-4B | all scored, n=390 | 141 → 26 | 29.5 [25.1, 33.8] | 81.6% [73.5, 89.4] | 0 |
| E3d: no block → H_all (all layers) | role errors | Gemma-4B | parsed unblocked, n=342 | 141 → 26 | 33.6 [28.7, 38.5] | 81.6% [73.5, 89.4] | 0 |
| E3d: no block → H_all (all layers) | `leak` label | Gemma-4B | all scored, n=432 | 131 → 25 | 24.5 [20.4, 28.7] | 80.9% [72.2, 89.1] | 0 |
| E3d: no block → H_all (all layers) | `leak` label | Gemma-4B | parsed unblocked, n=384 | 131 → 25 | 27.6 [23.0, 32.4] | 80.9% [72.2, 89.1] | 0 |

**Role errors, cell A -> cell B (order flip, FIN run)** [FIN]

| | Qwen-3B | InternVL3-2B | Gemma-4B |
|---|---|---|---|
| RB A -> B (of 390) | 42 -> 6 | 117 -> 10 | 143 -> 14 |
| Drop | 85.7% | 91.5% | 90.2% |

**Split of role errors** (full swap: hour slot = minute number; one-way copy: hour slot = correct hour; neither: any other hour slot)

| full swap / one-way / neither (total) | Qwen-3B | InternVL3-2B | Gemma-4B | Source |
|---|---|---|---|---|
| Cell A | 35 / 7 / 0 (42) | 44 / 70 / 3 (117) | 129 / 13 / 1 (143) | [FIN] |
| LW1, no block | 40 / 9 / 0 (49) | 22 / 82 / 6 (110) | 147 / 13 / 10 (170) | [LW1] |
| LW1, band block | 10 / 6 / 0 (16) | 8 / 33 / 2 (43) | 20 / 8 / 1 (29) | [LW1] |

**Non-role wrong answers after the band block** (wrong = minute slot wrong; scored keys) [LW1]

| | Qwen-3B | InternVL3-2B | Gemma-4B |
|---|---|---|---|
| Of keys wrong but not a role error with no block, still so under the band | 68 of 79 (86.1%) | 33 of 70 (47.1%) | 58 of 95 (61.1%) |
| Of keys still wrong under the band, share that are not role errors | 94 of 110 (85.5%) | 71 of 114 (62.3%) | 116 of 145 (80.0%) |

## Appendix: failed, not evaluable, not interpretable

| Result | Reason | Source |
|---|---|---|
| Notebook D first run | verify gate crashed (cross-device error in G4); G2 failed for Qwen-3B (0.85) and InternVL3-2B (0.83) (gold hour prefix; the later gate definition uses 100 trials; the trial count of this first run was not checked) | P 2026-11-05 post-run |
| Qwen gates at rp 1.05 | G8b 0.72 / 0.94 (36 of 50 and 47 of 50 keys, from the stored D2' gate run, `match_D2_results/results/mech_e3/<model>/verify.json`; 50 is that loop's key count, shown by G5 `50/50`); fixed by rp 1.0 | P 2026-11-06 third entry; P 2026-11-07 post-run |
| E1 InternVL3-2B | machinery check INVALID (gaps 6.7 / 12.5 accuracy points, 432 trials per cell, > 5): exploratory only; H-E1-1, H-E1-2 not supported | FINDINGS §2 |
| E1 Qwen-7B, InternVL3-8B | verify gate G5 failed: not evaluated | FINDINGS §2 |
| E2 F1a InternVL3-2B, standard prompt | minute-hand-region rule and cue / consistency rule not supported | FINDINGS §5a |
| E2 F1b (Qwen-7B), F2 (InternVL3-8B) | built, not run; Qwen-3B dropped (text-light pilot 0.093 of 432 < 0.15) | FINDINGS §1, §5 |
| E3c InternVL3-2B | not supported (48.8% of 82 wrong runs < 50%) | FINDINGS §2 |
| E3d InternVL3-2B | not supported (random-span +3.0 > 2) | FINDINGS §2 |
| E3d Qwen-7B | not supported (below the 4-point bar; ceiling) | FINDINGS §2 |
| E3e Qwen-3B | MIXED (rp 1.0) | FINDINGS §2 |
| Gemma G0 (fp16) | non-finite logits, both models; G0b: 12B bf16 OOM | FINDINGS §6, §6b |
| G1b (Gemma-4B, 128 tokens) | success rule not met (6 cap hits): sensitivity only | FINDINGS §7 |
| GE3d run 1 | gates G8 / G8b / G9 failed (prose replies); gates amended pre-run (P 14th); run 2 passed | FINDINGS §9, §11 |
| Gemma-4B reverse control | V2 failed (39.8% < 50%): not interpretable; V2 not amended | FINDINGS §17, §18 |
| Role isolation Gemma-4B | not supported (R-3: −5.5 / −6.5 points) | FINDINGS §17 |
| R: P3, P5, P6 | not supported (Gemma S2 +9.0; Gemma S2 leaks 45 < 54; photo hour 17.6% / 16.0% < 25%) | FINDINGS §13 |
| OG date prediction | not supported (0, 10, 0 swaps vs 1) | FINDINGS §21 |
| Battery P-1 | not evaluable (floor) for every task; P-2, P-4 no scorable cell; P-5 not evaluable; two InternVL3-2B date cells not interpretable (parse < 90%) | FINDINGS §21 |
| FIN-1/2 tasks | smoke gates skipped 5 of 8 model x task runs; Gemma-4B eggs IC parse 74.0% of 288: not interpretable; F2 not supported | FINDINGS §23 |
| D-1 | not supported in any model; D-2 Gemma-4B not scored (17 clocks) | FINDINGS §23 |
| FIN-4 (InternVL3-2B money blocks) | B1 failed (85.4% of 144 < 90%): not interpretable | FINDINGS §24 |
| Early phase | cross-model depth claim failed replication (diff +3.6%, CI [−7.9, +15.0] (two-sample bootstrap over clock pairs; neither cluster nor key)) | README |
| LW1, WD1 | no failure; all models evaluable | FINDINGS §27, §28 |

---

## Numbers with two values (cross-read of `FINDINGS.md` and `docs/HANDOVER_FACTS.md` against the source files)

These are the quantities that appear with more than one value. **No result file is wrong.** Two flags are real mistakes in the documents (#5 for Qwen-3B, #15); both fixes (last column) were **applied on 2026-11-28** (commit 6b1752f); the "Values and where" column of those rows describes the text before the fix. The other 14 come from a different run, dtype, denominator, definition or bootstrap. "Cite" is the one value the paper uses. "Paper citation rule" is how the paper labels it.

| # | Quantity | Values and where | Why they differ | Cite | Paper citation rule |
|---|---|---|---|---|---|
| 1 | E3d H_all minute change, InternVL3-2B, CI | **Resolved 2026-12-05:** FINDINGS §14, HANDOVER 3, `reverse_control_table.csv` and `GE3d_report.txt` now show the cited value. Before that, the string-label draw [+17.4, +27.3] (cluster bootstrap) appeared there. | Bootstrap draw: same run, data and estimate; only the cluster label type differed. Not a mistake | [+17.4, +27.5] (cluster bootstrap) | "+22.5 points [+17.4, +27.5] (cluster bootstrap); 432 keys; D3-IVL, fp16; paired cluster bootstrap over (N, H) cells; pre-registered E3d (PR-§4)" |
| 2 | E3d H_all minute change, Gemma-4B, CI | **Resolved 2026-12-05:** FINDINGS §14, HANDOVER 3, `reverse_control_table.csv` and `GE3d_report.txt` now show the cited value. Before that, the string-label draw [+16.4, +26.4] (cluster bootstrap) appeared there. | Bootstrap draw: same run, data and estimate; only the cluster label type differed. Not a mistake | [+16.0, +26.6] (cluster bootstrap) | "+21.3 points [+16.0, +26.6] (cluster bootstrap); 432 keys; GE3d run 2, bf16; cluster bootstrap; exploratory (PR-24)". The parsed-key primary (+24.0 [+18.1, +29.8] (cluster bootstrap), 384 keys) is reported beside it |
| 3 | Reverse control (N_all) minute change, Qwen-3B, CI | **Resolved 2026-12-05:** FINDINGS §14, HANDOVER 3 and `reverse_control_table.csv` now show the cited value. Before that, the string-label draw [−60.2, −47.0] (cluster bootstrap) appeared there. | Bootstrap draw: same run, data and estimate; only the cluster label type differed. Not a mistake | [−60.0, −46.8] (cluster bootstrap) | "−53.5 points [−60.0, −46.8] (cluster bootstrap); 432 keys; D3-Q, fp16; cluster bootstrap over (N, H), 10,000 resamples, seed 0; pre-registered control (PR-§4), no threshold, not part of the verdict rule" |
| 4 | Block-minus-random minute contrast (E3d H_all − random_all), CI | **Cluster bootstrap:** Qwen-3B +10.2 [+6.9, +13.4] (cluster bootstrap), InternVL3-2B +19.4 [+14.4, +24.5] (cluster bootstrap), Gemma-4B +22.7 [+17.6, +28.0] (cluster bootstrap) (FINDINGS §3 line 44, §11 lines 138 and 148). **Key bootstrap:** [+7.2, +13.2] (key bootstrap), [+15.0, +23.8] (key bootstrap), [+18.1, +27.3] (key bootstrap) (FINDINGS §26 lines 362-364; HANDOVER line 102). Both are in `posthoc_control_adjusted.csv` | **Bootstrap method.** Each section names its method. Not a mistake. (2026-12-06: the cluster values here used string labels; the numeric-label cluster intervals are in the §7 table) | Key bootstrap: +10.2 [+7.2, +13.2] (key bootstrap), +19.4 [+15.0, +23.8] (key bootstrap), +22.7 [+18.1, +27.3] (key bootstrap) | "Post hoc (PR-38); 432 keys, same keys in both cells; 95% key bootstrap (10,000, seed 0), the same method as LW1 (b)". Do not mix in the cluster values |
| 5 | Whole-time (HH:MM) gain of the H block | **+3.3 / +14.6 / −0.2:** FINDINGS lines 24, 130, 234, 246, 255 and update log 437-438 (log lines say 0.0 for Gemma); HANDOVER lines 60, 203; PREREG line 558 (0.0 for Gemma). **+3.2 / +13.9 / −0.3:** FINDINGS §17 line 286 (GE3dN) | **Qwen-3B is a real mistake.** In both runs (GE3dN V1: replies 100% identical) it is 274 → 288 of 432 keys = +3.24 points; "+3.3" is 66.7 − 63.4, a difference of rounded percentages. **InternVL3-2B is a different run and dtype:** 212 → 275 of 432 in E3d fp16 (+14.6) vs GE3dN bf16 (+13.9). **Gemma-4B is a different denominator:** 118 → 117 of 432 (−0.2) vs 384 parsed keys (−0.3) | +3.2 / +14.6 / −0.2 | "Whole-time accuracy; 432 keys; E3d runs D3-Q (fp16), D3-IVL (fp16), GE3d run 2 (bf16): Qwen-3B 274 → 288 (+3.2), InternVL3-2B 212 → 275 (+14.6), Gemma-4B 118 → 117 (−0.2)". **Fix (applied 2026-11-28, forty-third entry):** change "+3.3" to "+3.2" for Qwen-3B in FINDINGS lines 24, 130, 234, 246, 255 and HANDOVER lines 60, 203, and record it as a correction entry like the thirty-fourth. Leave the update-log lines and PREREG line 558 as written (log / append-only) |
| 6 | Gemma-4B role errors, cell-A prompt | **132** (`leak` label, G1 conversion test; FINDINGS §1 line 104, §10 line 130, §15) / **131** (same label, E3d intact cell regenerated in GE3d run 2; FINDINGS §11; HANDOVER line 151 explains) / **143** (F1 RB, FIN-2; FINDINGS §23) / **141** (F1 RB counted on the E3d intact replies; FINDINGS §27 line 401) / **170** (F1 RB on the held-out LW1 lead-ins; FINDINGS §27) | Definition (`leak` = minute 5H on all 432 keys vs F1 RB = minute 5H or H on 390 scored keys), run, and lead-ins. Not a mistake | **143** as the headline count | "Role-binding errors (RB), F1 definition, 390 scored keys of 432; FIN-2, bf16; pre-registered (PR-29)". Use 132, 131 and 170 only inside the E0, E3d and LW1 tables, each named with its own label and run |
| 7 | Qwen-3B / InternVL3-2B role errors, cell A | **40 / 117** (`leak` label; FINDINGS §1, §2, §15) vs **42 / 117** (F1 RB; FINDINGS §23, §25) vs **49 / 110** (LW1 held-out lead-ins; FINDINGS §27) | Definition and lead-ins, as #6. Not a mistake | **42 / 117** as the headline | As #6: "RB, F1 definition, 390 scored keys; FIN-1; Qwen fp16, InternVL3-2B bf16". 40 / 117 only for the pre-registered E3d rule (leak label, all 432 keys) |
| 8 | Minute accuracy in cells A, B, C', D', E, F, A'', B'' | Over **all 432 keys** (fig4; WD1 report; FINDINGS §25 manipulation check, e.g. E 6.5 / 12.0 / 54.2 / 61.6%) vs over **scored keys** (PR-37; FINDINGS §25 post-hoc note, e.g. A 66.7 / 51.8 / 30.0 / 97.9%, E 7.1 / 11.9 / 54.0 / 63.9%) | Denominator 432 vs 390 / 396. Not a mistake | All-keys values (fig4) | "Minute-slot accuracy, % of all 432 keys (unparsed counted wrong)". RB alone uses the 390 / 396 scored keys, stated in the caption |
| 9 | InternVL3-2B text-only minute accuracy, cell-A prompt | **49.8%** (notebook A conversion test and E3d intact, D3-IVL; both fp16) vs **49.5%** (FIN-1 cell A, bf16, `generate`) vs **50.9%** (GE3dN intact, bf16, blocked no-cache loop) vs **51.6%** (LW1, held-out lead-ins, bf16) | dtype (fp16 vs bf16), generation code path, and lead-ins. Not a mistake | 49.8% | "Minute accuracy, 432 keys, fp16 (notebook A)". Any other value only next to its own experiment, with "bf16 run" in the label |
| 10 | InternVL3-2B full swaps, intact | **44** (E3d intact D3-IVL fp16, error split; also FIN-1 cell A bf16) vs **42** (GE3dN intact, bf16; FINDINGS §17) | Run and dtype. Not a mistake | 44 | "Full swaps (hour N, minute 5H), 432 keys, fp16 E3d run". Use 42 only in the role-isolation table ("bf16 re-run") |
| 11 | Full swaps, cell A, Gemma-4B (also Qwen-3B) | **118** (error-split definition, hour N and minute 5H; FINDINGS §14-§15, §17) vs **129** (F1 swap count in the FIN-2 / WD1 tables, which also counts minute = H). Qwen-3B: 34 vs 35, same reason | Definition. Not a mistake | 118 (Qwen-3B 34) | "Full swaps, error-split definition, 432 keys". The 129 / 35 counts only beside the A / A'' comparison of WD1, labelled "F1 swap definition" |
| 12 | Gemma-4B whole-time accuracy, intact | **27.3%** (118 of 432, E3d intact, GE3d run 2) vs **27.5%** (FIN-2 / OG) vs **30.7%** (GE3dN intact, 384 parsed keys) vs **31.5%** (LW1 held-out lead-ins) | Run, denominator and lead-ins. Not a mistake | 27.3% | "Whole-time accuracy, 118 of 432 keys, bf16 (GE3d run 2)" |
| 13 | Cell E "converted anyway" (×5 applied to a minute given as 1-12) | **305 / 257 / 45 / 142 of 396** (FINDINGS §25; HANDOVER 3; PR-36 caveat) vs **274 / 234 / 44 / 109 of 363** (PR-37 strict count, which drops the 33 M = 12 keys where ×5 = 60 → "00") | Counting rule and denominator. Not a mistake | 305 / 257 / 45 of 396 (Qwen-7B 142) | "Post hoc (PR-36 / PR-37): answers whose minute = 5M mod 60, of 396 scored keys; LA1, Qwen fp16, InternVL3-2B bf16, Gemma-4B bf16" |
| 14 | Qwen-3B wrong given both hands right | **70.5%** (86 of 122, rp 1.0, notebook Q; FINDINGS §1) vs **55.0%** (rp 1.05 set of 111; FINDINGS §4) vs **66.0%** (README, 147 clocks, September run, ±1-number hand tolerance) | Decoding (rp 1.0 vs 1.05), clock set and hand definition. Not a mistake | 70.5% | "86 of 122 describe clocks with both hands exactly right; greedy, rp 1.0; fp16; descriptive (E0)". 55.0% only as the rp 1.05 sensitivity value |
| 15 | Models covered by the headline decoding line | FINDINGS header line 4: "all four models"; the study has six | **Real mistake: stale text** written on 2026-11-06, before Gemma. The Gemma checkpoints are decoded the same way (no penalty: `checkpoint_default=None` in `results/mech_e3_roleiso/gemma-3-4b-it/decoding_rep_penalty.txt`; not checked separately for Gemma-12B) | six | "Greedy decoding, repetition penalty 1.0, all six models". **Fix (applied 2026-11-28; recorded in the forty-fourth entry):** FINDINGS line 4, "all four models" → "all six models (decided for the Qwen and InternVL models on 2026-11-06; Gemma ships no penalty)" |
| 16 | Qwen-3B minute probe | **R² 0.94** (README; regression) vs **95.2%** (FINDINGS §7 line 109; 12-way accuracy) | **Different metric, same run and same row:** `probe_output/probe_results/summary.txt`, `hidden_last`, layer 21, 480 clocks, September probe run (before the pre-registration). Not a conflict | 95.2% (12-way) | "12-way accuracy 95.2% (chance 8.3%, shuffled labels 7.3%), last-token state, layer 21, 480 clocks; September probe run, exploratory". This metric matches Gemma-4B's 88.5% |

A note on how this list was built. Rows 1-3 were found by comparing FINDINGS against the CSV files named. The other rows come from a manual cross-read of FINDINGS sections 1-28 and HANDOVER sections 2-6, not from an automated scan of every number, so a pair outside these sections could be missing.

---

## Text-only language models behind the small VLMs (POST HOC, EXPLORATORY; 51st entry)

Source: `results/base_llm/base_llm_summary.csv` (every number below is read from it); one row per key in `results/base_llm/base_llm_raw.csv`. Kaggle T4, 2026-12-17. Pre-registered as the fifty-first entry of `PREREG_MECHANISM.md` (65th dated entry) and its addendum; descriptive only, no verdict rule. Script `run_base_llm.py`; it reuses the cell A / B prompts of `final_round.py` and `lw1.score` (the F1 definition). Cell A = minute hand first, cell B = hour hand first; 432 keys per cell; role errors are counted over the 390 scored keys, the other columns over all 432. "Other" = a role error whose hour slot is neither the correct hour nor N.

| Model | Cell | Parsed (of 432) | Minute correct | Whole-time correct | Role errors (of 390) | Full swaps | One-way copies | Other | Share removed, B vs A |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B (base) | A | 431 | 104 | 96 | 107 | 89 | 15 | 3 | |
| Qwen2.5-3B (base) | B | 423 | 112 | 112 | 7 | 0 | 7 | 0 | 93.5% |
| Qwen2.5-3B-Instruct | A | 432 | 88 | 67 | 119 | 76 | 28 | 15 | |
| Qwen2.5-3B-Instruct | B | 432 | 158 | 156 | 10 | 1 | 9 | 0 | 91.6% |
| Qwen2.5-1.5B (base) | A | 0 | 0 | 0 | 0 (not scorable) | 0 | 0 | 0 | not computable |
| Qwen2.5-1.5B (base) | B | 0 | 0 | 0 | 0 (not scorable) | 0 | 0 | 0 | not computable |
| Qwen2.5-1.5B-Instruct | A | 323 | 59 | 56 | 71 | 43 | 17 | 11 | |
| Qwen2.5-1.5B-Instruct | B | 366 | 65 | 61 | 12 | 1 | 10 | 1 | 83.1% |

- **Role errors, cell A → B, of 390:** Qwen2.5-3B 107 → 7; Qwen2.5-3B-Instruct 119 → 10; Qwen2.5-1.5B-Instruct 71 → 12; Qwen2.5-1.5B (base) not scorable.
- **Comparison with the VLMs already in this file** (same F1 definition, 390 scored keys; the "Hour first: final round, A → B" rows above): Qwen2.5-VL-3B cell A 42 → B 6; InternVL3-2B 117 → 10.
- **Unparsed counts:** parsed of 432 in A / B: Qwen2.5-3B 431 / 423, Qwen2.5-3B-Instruct 432 / 432, Qwen2.5-1.5B-Instruct 323 / 366, Qwen2.5-1.5B 0 / 0. Unparsed replies count as not correct for minute and whole time and are not role errors, so the Qwen2.5-1.5B-Instruct role-error counts (and its 83.1%) rest on fewer parsed replies in cell A (323) than in cell B (366).

**Notes.**
- Instruct models used the system prompt "You are a helpful assistant.", as in the VLM runs (the Qwen2.5 template default was replaced before any run; fifty-first entry, addendum). Base models got the raw prompt text.
- Greedy decoding, repetition penalty 1.0, fp16, at most 32 new tokens, batch size 1; three lead-ins, 432 keys per cell. The same three lead-ins as the VLM runs.
- No attention knockout was run on these models. The result says that the errors are present in the text-only models; it does not say where in them they arise.
- Gemma-3-4B has no text-only counterpart in this set, so there is no matching row for it.
- Base Qwen2.5-1.5B gave no scorable answers: no HH:MM appeared within 32 tokens in any of its 864 replies, so its role-error count of 0 is "not scorable", not "no errors".
- `results/base_llm/base_llm_run_config.json` records only the last model run (Qwen2.5-1.5B-Instruct): each model ran as a separate process and the file was rewritten each time. The per-model entries (rendered prompt, finite-logit check, seconds) of the other three models are therefore not stored in it.

**Sentence for the paper:** "The order-dependent role error is already present in the text-only Qwen2.5 language models before multimodal training."

---

## Slot-order tests (POST HOC, EXPLORATORY; 52nd and 53rd entries; results in the 54th)

Sources: `results/slot_order/` (SO1, 52nd entry) and `results/slot_order_json/slot_order_json_report.txt`, `slot_order_json_summary.csv` (SO2, 53rd entry; every number below is read from them). Kaggle T4, 2026-12-20 / 2026-12-21. Text only; the cell A sentence is kept and only the final question changes; same 432 keys, greedy, role errors over the 390 scored keys (`lw1.score`); the cell A re-run is the denominator and is string-identical to the stored cell A (432/432) for all three models in SO2 and for the two models that ran in SO1. Scripts `slot_order.py` and `slot_order_json.py`.

**SO1 (52nd entry): NOT INTERPRETABLE.** S1 = "How many minutes past the hour ... number only"; S2 = "Answer only in the form 'M minutes past H'".

| Model | A role errors | S1 parsed / role errors | S2 parsed | Note |
|---|---|---|---|---|
| Qwen2.5-VL-3B | 42 | 432 / 90 | 326 (75.5%) | S2 below the 80% bar |
| InternVL3-2B | 117 | 432 / 137 | 290 (67.1%) | S2 below the 80% bar |
| Gemma-3-4B | not run | not run | not run | skipped at the smoke gate (A 9, S1 10, S2 4 of 10) |

S1 is descriptive only: its role-error counts are above the A counts (90 vs 42, 137 vs 117). Many S2 replies were bare times such as "8:40".

**SO2 (53rd entry): MIXED by the pre-registered rule.** S2b = JSON `{"minute": <number>, "hour": <number>}` (minute first); S3 = JSON `{"hour": <number>, "minute": <number>}` (hour first).

| Model | Cell | Parsed (of 432) | Minute correct | Role errors (of 390) | % of A re-run |
|---|---|---|---|---|---|
| Qwen2.5-VL-3B | A | 432 | | 42 | |
| Qwen2.5-VL-3B | S2b | 432 | 311 | 10 | 23.8% |
| Qwen2.5-VL-3B | S3 | 432 | 250 | 20 | 47.6% |
| InternVL3-2B | A | 432 | | 117 | |
| InternVL3-2B | S2b | 432 | 37 | 33 | 28.2% |
| InternVL3-2B | S3 | 432 | 108 | 41 | 35.0% |
| Gemma-3-4B | A | 384 | | 143 | |
| Gemma-3-4B | S2b | 429 | 122 | 44 | 30.8% |
| Gemma-3-4B | S3 | 431 | 115 | 52 | 36.4% |

- **Rule (fixed in the 53rd entry):** a model supports slot-order if r_S2b <= 30% and r_S3 >= 50%, role-binding if both >= 50%; an account holds if at least 2 of 3 models support it. No model supports either, so the verdict is **mixed**; no single reading.
- **Validity:** all nine cells parsed >= 80% (Gemma A 88.9%: 48 prose replies without HH:MM); RB(A) 42 / 117 / 143 (all >= 20); smoke gates passed (parsed of 10 in A / S2b / S3: Qwen 10/10/10, InternVL3-2B 10/10/10, Gemma 9/10/9).
- **Forms:** requested key order 100% in every cell; fenced Qwen 361 / 327, InternVL3-2B 327 / 375, Gemma 429 / 431 (S2b / S3); extra text 0 except Gemma S3 (1); string numbers 0. Unparsed: 4 Gemma replies (S2b 3: `{"minute": 5", "hour": H}` with a stray quote; S3 1: `"minute": 00`, a leading zero), all `no_object`.
- **DESCRIPTIVE, post hoc, not part of the rule (no p-values).** (a) S3 alone has 35-48% of the role errors of A, so the answer format itself lowers them (the design does not separate format from order). (b) S2b is lower than S3 in all three models, by 10, 8 and 8 errors (10 vs 20, 33 vs 41, 44 vs 52). (c) Keys that are role errors in S2b only / S3 only / both: Qwen 3 / 13 / 7, InternVL3-2B 0 / 8 / 33, Gemma 11 / 19 / 33.
- **Sentence for the paper (as fixed in the 53rd entry for this verdict):** "Mixed: no single reading; both ratios per model: Qwen2.5-VL-3B S2b 24%, S3 48%; InternVL3-2B S2b 28%, S3 35%; Gemma-3-4B S2b 31%, S3 36%." Descriptive addition (post hoc): "Asking for the answer as JSON with the minute first left 24-31% of cell A's role errors, and with the hour first 35-48%."

---

## Exploratory follow-up tests SO3-SO7 (55th to 59th entries; results in the 60th)

Kaggle T4, 2026-12-28 / 2026-12-29 (UTC). Pre-registered exploratory; rule written before each run.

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

Sources: `results/recency/`, `results/so4_lm_block/`, `results/so5_paraphrase/`, `results/so6_random_draws/`, `results/so7_wording/` (each with its report file); full counts in the sixtieth entry of `PREREG_MECHANISM.md`.
