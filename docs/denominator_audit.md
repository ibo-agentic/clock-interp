# Denominator and statistics audit (2026-12-06; untracked)

**Update (same day, after the forty-eighth log entry).** The table and questions below are the audit as first written, before any change. The status of each listed place is in "Status after the fixes" at the end. New numbers: `results/stat_checks/` (`analysis/stat_checks.py`). `docs/paper_numbers.md` was edited; `FINDINGS.md` was not.

Covers `docs/paper_numbers.md` and `FINDINGS.md` section 29. No experiment was run; no existing file was changed. Counts marked **(audit)** were recomputed from stored replies for this file and are not in any result file.
Numbers that share source, denominator and method are grouped in one row.

## Codes

**Models:** Q = Qwen-3B, I = InternVL3-2B, G = Gemma-4B, Q7 = Qwen-7B.

**Key sets (text clock):**
- **432** = 144 (N, H) cells x 3 lead-ins; nothing excluded.
- **390** = 432 minus 42 (14 cells x 3): N = H mod 12 (12 cells) or H = (N mod 12) x 5 (cells (1,5), (2,10)), because a role error could not be told from the right answer. Unparsed replies stay in the 390 and count as "not a role error".
- **396** = 432 minus 36: M = H (look-alike cells E / F).
- **384** = Gemma-4B keys whose no-block reply parsed (48 lead-in replies never reach a time).

**Interval:** CL = cluster bootstrap over (N, H) cells; KEY = key bootstrap; none.

**Repeats.** No number is an average over repeated runs. Decoding is greedy, so each value comes from one run; a re-run of the same keys is a reproducibility check, not an independent sample. "1" = one run. "re-run" = another run of the same keys exists and gives the same or a slightly different value.
The 3 lead-ins of one (N, H) cell are not independent of each other: CL allows for this, KEY does not.

## Table

### paper_numbers section 3 (setup)
| Numbers | Source | Denominator | Excluded / why | Pairing | Interval | Repeats |
|---|---|---|---|---|---|---|
| Layers 36/28/28/28/34/48; token caps 32/256/128/120/24 | `verify.json`, run configs | not a statistic | - | - | none | - |
| Keys 432; exclusions 42 -> 390, 36 -> 396 | PR-29, PR-32 | as defined | see codes (checked: 14 cells) **(audit)** | - | none | - |
| Images 500 / 480 / 480 / 500 | FINDINGS 1, 7, 13 | image sets | none stated | - | none | - |
| 64 dated entries (as of 2026-12-06); 47 runs; 89.81 / 3.87 / 85.94 h and by phase | PREREG, `run_history.md` | counts | 10 runs have no duration | - | none | - |

### Section 4 (probes, images)
| Numbers | Source | Denominator | Excluded / why | Pairing | Interval | Repeats |
|---|---|---|---|---|---|---|
| Probe accuracies, shuffled control, R² | probe `summary.txt` files | 480 clocks (test split scheme not checked here) | none stated | unpaired | none | 1; layer picked by maximum R² on the same data reported |
| Final answers right minute 2.5 / 17.1 / 10.2 / 4.0% | same, FINDINGS 7 | **not stated in the table**; 4.0% = 19 / 480 | - | - | none | 1 |
| Exact HH:MM, hour, minute: synthetic | FINDINGS 1, 13 | 500 | none | models unpaired | none | 1 |
| Same: real photos | FINDINGS 13 | 500 | none | unpaired | none | 1 |
| Styled clocks 0.2-5.4% | FINDINGS 13 | **not stated** (7 cells) | not checked here | - | none | 1 |
| Image swap + leak share, behaviour | `image_role_errors_report.txt` | 500 - correct (437-498; differs by model; includes unparsed) | correct answers | permutation null | permutation p95 only | 1 |
| Image share, describe | same | 480 - correct (237-465) | correct answers | permutation null | same | 1 |
| Wrong given both hands right 70.5% ... 9.0% | FINDINGS 1 | **subset, differs by model**: 122 / 243 / 144 / 234 / 27 / 111 of 480 | clocks without both hands described right | unpaired | none | re-run (D-1 repro 98.3-100% on 60 clocks) |

### Section 5 (text route)
| Numbers | Source | Denominator | Excluded / why | Pairing | Interval | Repeats |
|---|---|---|---|---|---|---|
| Minute accuracy 64.4 ... 92.4% (39.4% at 128 tokens) | `conversion_test.csv` | 432, unparsed = wrong | none | models unpaired | none | re-run; dtype and token cap differ by model |
| `leak` counts 40/6/117/2/132/16; swap / one-way / other | `error_split.csv` | 432 (`leak` = minute 5H, not correct) | **none**; differs from the 390 rule | same keys | none | re-run (G: 132 here, 131 in E3d) |
| Whole-time cell A 63.4 ... 27.5% | FIN-1/2 (HANDOVER 4a) | 432 | none | - | none | re-run |

### Section 6 (order, conversion, wording)
| Numbers | Source | Denominator | Excluded / why | Pairing | Interval | Repeats |
|---|---|---|---|---|---|---|
| RB cells A, B, C', C, D', D | `final_clock.csv` | 390 | 42 | cells paired by (lead, N, H) | none | 1 (A re-run in other experiments) |
| RB cells E, F | `lookalike.csv` | **396** | 36 (M = H) | paired by key, on a different key set from A | none | 1 |
| RB A'', B'' | `wd1.csv` | 390 | 42 | paired | none | 1 |
| Percent of A: 14/18/3, 12/4/6 | same | ratio of counts, 390 / 390 | - | paired | none | 1 |
| Percent of A: 24/44/16 (E) | LA1 | ratio of counts, **396-key count / 390-key count** | different sets | partly | none | 1 |
| Percent of A: 55/73/41 (A'') | WD1 | 390 / 390 | 42 | paired | none | 1 |
| Full swaps A / A'' 35/16, 44/10, 129/46, 4/3 | fig4 CSV | 390 (F1 swap definition) | 42 | paired | none | 1 |
| Minute accuracy A / A'' / B / B'' | fig4 CSV | **432**, in the same table as 390-key RB | none | paired | none | 1 |
| Parse rates, lowest cell | fig4 CSV | 432 | none | - | none | 1. G parses 384 (A), 385 (B), 351 (C'), 422 (D') **(audit)** |
| Convert-anyway 305/257/45/142; 274/234/44/109 | PR-36, PR-37 | **396** and **363** | 363 also drops the 33 M = 12 keys | - | none | 1 |

### Section 7 (causal)
| Numbers | Source | Denominator | Excluded / why | Pairing | Interval | Repeats |
|---|---|---|---|---|---|---|
| E3d leaks intact -> block (random) | `e3d_summary.csv` | 432 | none (`leak`) | paired | none in table | re-run (GE3dN) |
| E3d minute change +9.3/+22.5/+21.3/+1.4 | same | 432 | none | paired | CL, numeric labels, 10,000, seed 0 | re-run |
| Gemma +24.0 | same | **384** | unparsed no-block replies | paired | CL | re-run |
| Random-span change -0.9/+3.0/-1.4/0.0 (-1.6) | same | 432 (384) | as above | paired | **none shown** | 1 random draw per key |
| Holm p values | `e3d_family_holm.csv` | 432 | none | paired | permutation p, Holm over 3 models | 1 |
| Whole-time +3.2/+14.6/-0.2 | `e3d_error_split_report.txt` | 432 | none | paired | none | re-run |
| Reverse control -53.5, -42.6 | `e3d_summary.csv` | 432 | none | paired | CL | 1 |
| Role isolation swaps 34->1, 42->0, 118->3 | `roleiso_report.txt` | 432 (Q, I), **384** (G) | G unparsed | paired | none | re-run |
| R-1, R-2 | same | 432 / 432 / 384 | same | paired | CL with **string labels** "N_H" | 1 |
| R-3 random controls | same | 432 / 432 / 384 | same | paired | none shown in the table | 1 draw per key |
| R-4 98.4/98.7/96.7% | same | **keys whose no-block hour slot is right** (about 373 / 375 / 180; from the percentages, **not stated**) | other keys | paired | none | 1 |
| Verdict text "random_both 426/426 fired" (I) | same | keys with a ':' | 6 without | - | - | - |
| Block minus random, minute | `posthoc_control_adjusted.csv` | 432; G 432 / 384 | as above | paired | **KEY** (CL also in the file) | 1 draw per key |
| E3d swaps block vs random 8/36, 5/44, 17/122, 2/4 | same | 432 | none | paired | none | 1 |
| Whole-time block minus random | same | 432 (G 384 value +1.0 not shown) | - | paired | KEY | 1 |

### Section 8 (layer windows)
| Numbers | Source | Denominator | Excluded / why | Pairing | Interval | Repeats |
|---|---|---|---|---|---|---|
| LW1 RB intact / H_all / H_win / rand_win | `lw1_heldout.csv` | 390 | 42 | paired | none | 1 |
| (a) shares 106/87/98% | `lw1_report.txt` | difference of 390-key counts | 42 | paired | none | 1 |
| (b) H_win - rand_win +5.3/+15.3/+26.9 | same | **432** | none | paired | **KEY** | 1 draw per key |
| (c) -0.2/-0.5/+0.2; minute % | same | 432 | none | paired | none | 1 |
| Gemma discovery RB per window | `lw1_discovery.csv` | 390, original prompts | 42 | paired | none | 1 |
| E3d window and cumulative sweeps | `e3d_summary.csv` | **432, `leak` label**, original prompts, in the same section as 390-key RB | none | paired | none | 1 |

### Section 9 (generality)
| Numbers | Source | Denominator | Excluded / why | Pairing | Interval | Repeats |
|---|---|---|---|---|---|---|
| OG errors 6/8/12/0; swaps 34->6, 44->0, 118->6 | `order_flip.csv` | 432, `leak` | none | paired | none | re-run (V1: 100% / 97.0% identical) |
| FIN cell B 6/10/14/0 | `final_clock.csv` | 390, F1 RB | 42 | paired | none | 1. On the `leak` / 432 definition FIN B is 6/8/12, equal to OG **(audit)** |
| Whole-time +21.3/+24.1/+21.8 | OG report | 432 | none | paired | CL in the report, **not shown** in paper_numbers | 1 |
| Battery 0-1, 0-11 | `battery_report.txt` | **612 or 648** key-orders | ties u = v | paired | none | 1 |
| OG date 0/10/0 vs 1 | OG | 648 | ties | paired | none | 1 |
| Money RC 27 vs RN 48 | `final_round_report.txt` | **272** of 288 (**not stated** in paper_numbers) | u = v or u = factor x v | paired | McNemar, Holm | 1 |
| Eggs RC 2 | same | **277** of 288 (**not stated**) | same rule | paired | same | 1 |
| 5 of 8 runs skipped | same | model x task runs | smoke gate | - | none | - |
| D-1 describe RB 42->65, 72->64, 30->34 | same | **433** of 480 clocks **(audit; not stated anywhere read)** | 47 ambiguous | paired by clock | none | 60-clock repro 98.3-100% |

### Section 10 and FINDINGS section 29
| Numbers | Source | Denominator | Excluded / why | Pairing | Interval | Repeats |
|---|---|---|---|---|---|---|
| Clause 1: 42/117/143 = 10.8/30.0/36.7%; held-out 49/110/170 | FIN, LW1 | 390 | 42 | models unpaired | none | two prompt sets, same (N, H): not independent samples of N, H |
| Clause 2: swap / one-way / neither | FIN, LW1 | subsets of the RB counts above | - | paired | none | 1 |
| Clause 3: A/B/C'/D'; 78/78/89% | FIN | each cell 390; the share is over the 4-cell sum of errors | 42 | paired | none | 1 |
| Clause 4: 85.7/91.5/90.2% | FIN | ratio of 390-key counts | 42 | paired | none | 1 |
| Claim map OG "40->6, 117->8, 132->12" | `order_flip.csv` | **432, `leak`, in the same cell as 390-key FIN numbers** | none | paired | none | - |
| Clause 5: 67.3/60.9/82.9% | LW1 | ratio of 390-key counts | 42 | paired | none | 1 |
| Clause 6: -0.23/-0.46/+0.23; whole -0.23/-0.46/0.00 | LW1 | **432**, in the same sentence of the claim as 390-key role errors. On 390 keys minute is -0.26/-0.26/+0.26 **(audit)**, still within 0.5 | none | paired | none | 1 draw per key |
| Non-role wrong, row 1: 68/79, 33/70, 58/95 | LW1 | keys (of 390) wrong but not role errors with no block | others | paired | none | 1 |
| Row 2: 94/110, 71/114, 116/145 | LW1 | keys (of 390) still wrong under the band | others | paired | none | 1 |

### Appendix and two-values list
| Numbers | Source | Denominator | Excluded / why | Pairing | Interval | Repeats |
|---|---|---|---|---|---|---|
| Gates 0.85/0.83, 0.72/0.94 | PREREG | **not stated** | - | - | none | - |
| E1 gaps 6.7/12.5; text-light 0.093; E3c 48.8%; B1 85.4%; eggs parse 74.0% | FINDINGS | **not stated** | - | - | none | - |
| Depth claim +3.6% [-7.9, +15.0] | README | clock pairs (n not given in paper_numbers) | - | **unpaired** (two-sample) | two-sample bootstrap | 1 |
| Rows 1-4 (alternative intervals) | as listed | 432 | none | paired | CL numeric, CL string, KEY: each named | same data |
| Rows 5-7, 10-12 | as listed | 432 / 390 / 384, each named in the row | per code | - | none | different runs |
| Row 8 minute accuracy | fig4 vs PR-37 | **432 vs 390 / 396** | named | - | none | same data |
| Row 9 49.8/49.5/50.9/51.6% | 4 runs | 432 | none | - | none | different dtype, code path, lead-ins |
| Row 13 | PR-36/37 | 396 vs 363 | named | - | none | same data |
| Row 14 70.5/55.0/66.0% | 3 runs | 122 / 111 / 147 clocks | different subsets and sets | - | none | different decoding |

## Questions

### a) Greedy decoding and randomness
**Greedy:** yes, in the generation code I searched: `do_sample=False` (`adapters.py` 296, 445, 558; `mech_e3.py` 104; `intervene.py` 613; `eval_prompt2.py` 98) and argmax in the blocked loops (`mech_lib.py`). This is a code check, not a per-run log check. Decoding settings did differ (Qwen repetition penalty 1.05 in early and sensitivity runs; dtype by run).
**Greedy is not bit-identical across runs:** OG V1 97.0% (I), GE3dN V1 97.5% / 97.7% (I), D-1 repro 98.3% (I).
**Uses of randomness (all seeded):**
| What | Where | Seed | Draws |
|---|---|---|---|
| E3d random-span block | `mech_e3.py` 956 | Python hash((lead, N, H)); positions not stored | 1 per key |
| E3b / E3c random positions | `mech_e3.py` 686, 805 | hash((lead, N, H, l)) | 1 per key and layer |
| Role-isolation random cells | `mech_e3.py` 902-903 | hash((lead, N, H)), and with 7919 | 1 per key |
| Battery block random cells | `battery_blocks.py` 173-174 | hash((ti, u, v)) | 1 per key |
| LW1 random-words control | `lw1.py` 91 | CRC32 "LW1-lead-N-H"; positions stored | 1 per key |
| Cluster bootstrap, sign-flip | `mech_lib.py` 575, 588 | 0 by default | 10,000 |
| Key bootstrap | `analyze_LW1.py` 41; `posthoc_control_adjusted.py` 40 | 0 | 10,000 |
| Image permutation null | `analyze_image_role_errors.py` 62 | fixed argument | - |
| E1 / E2 random controls and noise | `mech_e1.py` 123; `mech_e2.py` 45, 257 | fixed seed | - |
| Stimulus generation, photo subsample | `clocks.py`, `balanced_clocks.py`, `conversion_test.py` 83, `prep_ticktock_photos.py` 33 | fixed | - |
| Probe splits / shuffled labels; early-phase patching and replication | `probe.py` 544; `intervene.py`, `heads.py`, `knockout.py`, `analyze_replication.py` | fixed | - |
No random control was repeated with a second draw: **NOT DONE**.

### b) Does LW1 store damage (correct_to_wrong, wrong_to_correct)?
**NOT DONE as a stored result.** `results/lw1/lw1_report.txt` and `analysis/analyze_LW1.py` have no such counts. `results/lw1/<model>/lw1_heldout.csv` has the raw replies, so they can be derived. **(audit)**, minute slot, 432 keys, against no block, written correct->wrong / wrong->correct:
| Cell | Q | I | G |
|---|---|---|---|
| H_all | 7 / 38 | 10 / 84 | 17 / 151 |
| H_win (the band) | 5 / 27 | 13 / 77 | 12 / 129 |
| rand_win | 2 / 1 | 4 / 2 | 1 / 2 |

### c) LW1 held-out: what changed
- **Changed: the opening sentence only.** Held-out (`lw1.py` `LEADS_HELDOUT`): "Read the description below." / "A clock is described in words." / "Here is a description of a clock face." Original (`text_only_v2.py` `LEAD_INS[0..2]`): no opening sentence / "Consider a standard 12-hour analog clock." / "Here is a question about reading a clock."
- **Same:** both hand sentences, the question, and "Answer only in HH:MM format." `lw1.check_prompts` asserts this byte for byte.
- **Same:** the 144 (N, H) number pairs. "Held-out" means new lead-ins, not new numbers.
- One original lead-in is empty and no held-out one is.

### d) Where 390 and 432 (or other sets) could be mixed
See the list below.

## Places where the denominator is unclear or mixed

**Mixed**
1. **Claim, clauses 5-6 (FINDINGS 29):** role errors on 390 keys, accuracy change on 432, in one sentence, neither stated in the claim. The conclusion also holds on 390 (largest change 0.26) **(audit)**.
2. **LW1 verdict and table (paper_numbers 8):** (a) uses 390, (b) and (c) use 432. The section's opening line says so; the table rows do not.
3. **LA1 (section 6):** "24 / 44 / 16% of A" and the 30% / 50% thresholds compare 396-key counts with 390-key counts. As rates they are about 23.5 / 42.9 / 15.8% **(audit)**; the verdict is the same.
4. **Section 6 table:** minute accuracy and parse rate (432) sit under RB (390 or 396).
5. **Claim map, "hour first" row:** OG numbers (432, `leak`) next to FIN numbers (390, RB), although section 9 says never to mix them.
6. **Section 9 bullet "Order flip":** whole-time and swaps (432) in the same bullet as the FIN cell B (390). Labelled, but easy to mix.
7. **Section 8:** the E3d window sweep (`leak`, 432) and the Gemma discovery (RB, 390) are presented as the same kind of count.
8. **Section 7 Gemma columns:** some rows give 432, role isolation gives 384, "432 / 384" columns have single values in some rows (swaps, whole-time).

**Unclear (not stated where the number appears)**
9. Money (272 of 288), eggs (277 of 288), D-1 describe (433 of 480).
10. R-4 percentages: subset of keys with a right hour slot; size not given.
11. Appendix gate values, E1 gaps, text-light, B1, eggs parse: no denominator.
12. "Final answers with right minute" and styled-clock range: no denominator in the row.
13. RB over 390 counts unparsed replies as "not a role error". Gemma parses 351-422 of 432 depending on the cell, so cross-cell comparisons for Gemma partly reflect parse rate. Held-out LW1 parses 432.

## Other statistical points found on the way
14. **"All above the permutation 95th percentile" (image share, section 4) is not supported as written.** Swaps alone are above it for all models (±3 min). Leaks alone are not: Q behaviour 0.6% vs p95 1.0%; Q describe 1.2% vs 1.2%; G describe 1.9% vs 1.9%. A percentile for the sum is not in the report. FINDINGS 22's "above chance" has the same issue.
15. **LW1 (b) and the post-hoc contrasts use KEY, E3d uses CL.** KEY treats 3 lead-ins of one cell as independent. LW1 (b) has no stored CL version; the post-hoc file has both.
16. **Counts and percentages in the claim have no interval.**
17. **"58 dated entries" was out of date** (the log has 64 as of 2026-12-06); updated in docs/paper_numbers.md, docs/run_history.md and docs/HANDOVER_FACTS.md after the window sweep.

## Status after the fixes (post hoc, exploratory)

| Item | Status | What changed in `docs/paper_numbers.md` |
|---|---|---|
| 1 claim clauses 5-6 | fixed | denominators added to the claim and clauses 3-5 in FINDINGS 29; claim map says "of 390" for role errors, "of 432" for accuracy, and adds -0.26 / -0.26 / +0.26 on 390 |
| 2 LW1 table | fixed | every row names its denominator |
| 3 LA1 ratios | fixed | matched 390 / 390 ratios 14 / 39 / 16% added (E counts 6 / 46 / 23; F 2 / 4 / 0); registered 24 / 44 / 16% kept as the rule's input; verdict same |
| 4 section 6 table | fixed | each row names 390, 396 or 432 |
| 5 claim map "hour first" | fixed | OG `leak` / 432 numbers removed from the cell (they stay in section 9) |
| 6 section 9 order flip | fixed | 432 / `leak` and 390 / F1 labelled |
| 7 section 8 sweeps | fixed | role-error rows of 390 added to the E3d window sweeps; `leak` rows labelled of 432 |
| 8 section 7 Gemma columns | fixed | each value says 432 or 384; the contrast table has separate columns |
| 9 money, eggs, D-1 | fixed | 272 and 277 of 288; 433 of 480 |
| 10 R-4 | fixed | 367 of 373, 370 of 375, 174 of 180 |
| 11 appendix | **partly** | E1, text-light, E3c (82 wrong runs of 100), B1, eggs now stated. G8b 0.72 / 0.94 = 36 / 50 and 47 / 50 (stored D2' run; 50 from G5 `50/50` in the same loop); first-run G2 trial count not checked |
| 12 right-minute and styled rows | fixed | 480; 500 per cell |
| 13 Gemma parse rate | checked | sensitivity table added to section 6; no pre-registered verdict changes |
| 14 "above the 95th percentile" | fixed in paper_numbers and FINDINGS 22 | combined swaps + leaks is above p95 for all 6 models in both sets at +/-3. Exact match: not above for describe Q and Q7. Leaks alone still are not above for the cases listed in item 14 |
| 15 KEY vs CL | fixed | cluster intervals beside key intervals; 48 contrasts, none changes whether it excludes 0 |
| 16 no interval on claim counts | fixed for role-error drops (forty-ninth entry) | interval table added to section 10 |
| 17 "58 dated entries" | fixed (64 as of 2026-12-06) | - |

