# Final check, part 2 of 3: methods, results and every number

Paper: `Clock-paper.docx` (the version with "when attention heads are steered, so we ran ten further draws per key"). Checked 2026-12-29. Nothing in the paper, data, log or existing code was changed, and no model was run. Check scripts are in `analysis/final_check/`.

## 1. Summary

| Verdict | Claims |
|---|---|
| MATCH | 191 |
| ROUNDING | 0 |
| MISMATCH | 6 |
| WRONG DENOMINATOR | 0 |
| NOT CHECKED | 1 |
| **Total** | **198** |

One row of the table in section 4 is one claim, which can hold several numbers. Every count, percentage and accuracy that could be recomputed from raw replies reproduces, except the Gemma image role errors. The other mismatches are statements about method (token limit, repetition penalty, how two intervals were made) and one "one" that contradicts Appendix C. The most serious problems are not wrong numbers but results that are left out.

## 2. Real problems, worst first

### P1. The money task is missing from "few in other tasks" and "only in clock prompts"
- **Sentences:** Introduction: "we found few in other tasks that pair two numbers (none or almost none in coordinates and scoreboards; 11 for InternVL3-2B on dates)." Conclusion: "We saw the error reliably only in clock prompts."
- **Wrong:** InternVL3-2B, the only small model that could be scored on money, made 48 of 272 role errors (order changed only) and 27 of 272 (order and conversion). That is 18% and 10%. Section 4.4 says so itself, so the paper contradicts itself.
- **Raw file:** `results/final/internvl3-2b/final_money.csv`.
- **Smallest change:** Introduction: add "; in a money task, however, InternVL3-2B, the only small model that could be scored, made 27 and 48 of 272". Conclusion: "We saw the error mainly in clock prompts; InternVL3-2B also made it in a money task."

### P2. A pre-registered verdict on recency is left out
- **Sentences:** "Copying the last number therefore does not explain the error, although a preference for the last clock-hand number remains possible." Abstract: "We label every result by its pre-registration status and report the rules that failed."
- **Wrong:** The twenty-third entry pre-registered an order flip with two readings. All three small models met the **recency reading**. Leak counts fell from 40 to 6, 117 to 8 and 132 to 12 (of 432); full swaps from 34 to 6, 44 to 0 and 118 to 6. Neither the Recency paragraph nor Appendix C mentions it. The entry also says this design cannot separate recency from copying the first number into the first slot.
- **Raw file:** `results/order_generality/<model>/order_flip.csv`.
- **Smallest change:** add to the Recency paragraph: "An earlier pre-registered order flip met its rule for a recency reading in all three small models (leaks 40 → 6, 117 → 8 and 132 → 12 of 432). That design cannot separate recency from copying the first number into the first slot, so we ran the test above."

### P3. "The one confirmatory success" contradicts Table C1
- **Sentences:** Conclusion: "We report the one confirmatory success, the failed rules and the post hoc analyses alongside it." Section 4.2: "is our one confirmatory success."
- **Wrong:** Table C1 has other confirmatory tests with the verdict "supported" (P1 and P2).
- **Raw file:** Table C1 itself; `PREREG_MECHANISM.md`, ninth entry.
- **Smallest change:** "our one confirmatory success in the main text" (both places).

### P4. Gemma image role errors are 32 → 44, not 30 → 34
- **Sentence:** "Naming the hour first in a describe-then-answer prompt did not reduce role errors on images (42 → 65, 72 → 64, 30 → 34)."
- **Wrong:** Under the definition in the paper and in the twenty-ninth entry ("5 × (H mod 12) or H"), Gemma-3-4B is **32 → 44**. The project script (`analysis/analyze_final_round.py`, `img_rb`) reduces the hour to H mod 12 and then compares with H, so at 12 o'clock an answer with minute 12 is not counted. Qwen (42 → 65) and InternVL (72 → 64) are not affected. Also, InternVL did go down; the rule was a drop of more than 50%.
- **Raw files:** `results/gemma-3-4b-it/describe.csv`, `results/final/gemma-3-4b-it/describe_hourfirst.csv`.
- **Smallest change:** "did not halve role errors on images (42 → 65, 72 → 64, 32 → 44)". The verdict (D-1 not supported) does not change.

### P5. Two intervals in Table C1 are not clustered over (N, H)
- **Sentences:** Section 3: "We report 95% bootstrap intervals clustered over the (N, H) pairs ... The one exception is the minute-accuracy test of the held-out window experiment (Table 4)". Table C1: "difference −13.1 [−23.8, −3.3]" and "+9.0 [+3.7, +14.3] with ticks only".
- **Wrong:** The transplant interval is a bootstrap over single clocks. Clustered over its 36 (N, H) pairs it is about **[−33, +7]**, which includes zero. The P3 interval is over single keys; clustered it is **[+2.5, +15.3]**. Both verdicts stay the same.
- **Raw files:** `results/mech_e3/qwen2.5-vl-3b/e3e_transplant.csv`; `results/gemma-3-4b-it/conversion_test_s2_ticks.csv` and `conversion_test.csv`.
- **Smallest change:** add to the Table C1 caption: "The intervals for the description transplant and P3 are bootstraps over clocks and keys, not over (N, H) pairs; clustered, the transplant interval includes zero."

### P6. The role error on images uses a definition the paper never gives
- **Sentence:** "role errors make up 6–17% of wrong direct answers on 500 synthetic clocks (six models; 6–13% in the three small models)" (Introduction and Section 4.4).
- **Wrong:** The numbers reproduce only with a geometric rule: the minute is within ±3 of where the hour hand points. With the Section 3 rule (minute = 5H or H) the range is 4.4–13.6% (small models 8.6–12.9%). With an exact geometric match it is 1.4–6.0%.
- **Raw files:** `results/<model>/results.csv`.
- **Smallest change:** after "role errors" add "(on images: a minute within 3 of where the hour hand points)".

### P7. Two decoding statements in Section 3 are not true for every run
- **Sentence:** "Decoding is greedy with repetition penalty 1.0 for all models, with at most 32 new tokens for text prompts (InternVL3-8B 128, Gemma-3-12B 256)."
- **Wrong:** (a) The JSON cells S2b and S3 (Table B1, text prompts) used **64** tokens. (b) The Qwen image-probe runs (September) came before the penalty setting and used the checkpoint default **1.05**. They give the 2.5% and 17.1% "final answers" figures.
- **Raw files:** `results/slot_order_json/<model>/slot_order_json_run_config.json`; `probe.py` and `probe_output/activations/index.csv` (dated 2026-09-21); log entry of 2026-11-06 (fourth).
- **Smallest change:** add "(the JSON cells of Appendix B: 64; the Qwen image-probe runs predate this setting and used the checkpoint's 1.05)".

### P8. Three phrases go further than the data
| Sentence | Why | Smallest change |
|---|---|---|
| "We identify conditions under which it appears: the minute is named first, as a clock-face number" | It also appears with the hour first (6, 10, 14) and with no ×5 (6, 21, 4). | "under which it is most frequent" |
| "By the pre-registered rule this is an interaction: errors need both the minute first and the clock-number form." | Same numbers: errors remain without either one. | "most errors need both" |
| Related work: "on images it accounts for part of such an encoded-but-unused gap"; Section 4.4: "Role errors explain only part of this" | No causal test on images, and the abstract says a shared cause is not shown. | "on images, answers of this form make up part of that gap"; "Role errors are only part of this" |

### P9. Appendix C leaves out tests that failed or could not be scored
- **Sentence:** Limitations: "Further pre-registered tests, several of which failed, are summarised in Appendix C."
- **Wrong:** These are in the log but nowhere in the paper (outcomes as the log reports them; only the order flip was recomputed here):

| Test (log entry) | Outcome |
|---|---|
| Order flip (23rd) | recency reading in all three small models (see P2) |
| Date-task prediction (23rd) | not supported (InternVL3-2B 10 of 648; Gemma and Qwen 0) |
| D-2, hour-first describe: wrong although both hands described right (29th) | supported for Qwen (70.5% → 52.1%), not for InternVL (0.7% → 8.5%), Gemma not scored |
| Block on the money task (29th; results 33rd) | not interpretable (replication 85.4%, needed 90%) |
| Battery P-3, P-4, P-5 (25th) | no order effect of 5 points or more; P-4 and P-5 not evaluable |

- **Smallest change:** add rows to Table C1 for these, or write "Some further pre-registered tests are summarised in Appendix C; the full list is in the log."

### P10. Appendix D contradicts itself on status
- **Sentence:** "All tests here were pre-registered as exploratory on 2026-12-29" (start of Appendix D), followed by "Lead-in (post hoc)."
- **Smallest change:** "All tests here except the lead-in split were pre-registered ..."

## 3. Things a reviewer could question (not errors in the numbers)

1. **Proof of order for role isolation and the Gemma reverse control.** Entries 18–20 were first committed in the same commit as their results (5839134, 2026-11-15). Git therefore does not show they were written before the run. The code uploaded for the run already names the "nineteenth deviations entry", which supports the entry existing, but not its thresholds. All other tests in the paper were committed before their run files.
2. **Gemma verify gates were changed after a failed run** (fourteenth entry, before any result). Section 3 says gates "must pass before a result counts" and does not mention this.
3. **A sensitivity result the log promised to report is missing.** The description transplant at penalty 1.05 gave "language-side supported"; at 1.0 it gave "mixed". Only "mixed" is in Table C1.
4. **Gemma parse rates.** Unparsed replies count as not a role error: 48 of 432 in cell A, 81 in C′, 53 in E. "Left only 3%" for Gemma's C′ is partly from the cell with the lowest parse rate (81%). Tables 2 and B1 do not show this except in Appendix B's text.
5. **Look-alike percentages.** "14%, 39% and 16%" are the post hoc 390-key counts. On the pre-registered 396 keys they are 24%, 44% and 16%; the verdict holds, but Qwen is then close to the 30% bar. Section 4.1 does not say "post hoc" there (Table 2's caption does).
6. **Cells E and F.** Section 3 gives the correct minute as (N mod 12) × 5. In E and F it is N. Table A1 implies it but does not say it. (The two keys where this could matter changed no count.)
7. **"Larger windows add about 8 points for Qwen2.5-VL-3B (67.3% at six layers)".** At eight layers it is 61.2%, only 2 points above two layers. "Up to about 8 points" is safer.
8. **"(94 of the 110 still wrong ...)"** is on the 390 scored keys (on 432 keys: 116 of 132). The sentence does not say which.
9. **Same quantity, different runs.** Gemma no-block role errors 143 (Table 2) and 141 (Table D4); Gemma cell A whole-time 119 (Section 4.1) and 118 (Section 4.2); Qwen2.5-3B-Instruct 119 (Section 4.1) and 117 (Section 4.3); base 107 and 108. Appendix D explains only the last two.
10. **"Numbered pre-registration entries run to the sixtieth".** The sixtieth is a results entry, so "numbered entries" is more exact. The "75 dated entries" count includes one amendment block that the log itself says is not a separate entry.
11. **"Narrowly failed"** for InternVL: the control was +3.0 against a bar of 2, and ten more draws averaged +3.2.
12. **"Perception cannot be its only source."** The text result shows the confusion can arise without an image. It does not show that the confusion seen on images has a second source.
13. **Table C1 labels.** The swap patching, restoration and hour-12 rows have no "confirmatory/exploratory" label, although the appendix says labels follow the pre-registration.
14. **Appendix D dates.** The log entries are dated 2026-12-29 (local time); the run files of SO4–SO6 carry 2026-12-28/29 UTC times. The commits are before the runs.

## 4. Number table

Verdicts: MATCH, ROUNDING, MISMATCH, WRONG DENOMINATOR, NOT CHECKED. "R/" means `results/`. Intervals that differ by up to 0.3 (or within seed-to-seed spread) are MATCH.

### Abstract

| # | Where | Paper | Recomputed | Raw file | Verdict |
|---|---|---|---|---|---|
| 1 | Abstract | role errors in 11–37% of scored prompts | 42/390 = 10.8%, 143/390 = 36.7% | R/final/*/final_clock.csv | MATCH |
| 2 | Abstract | dropping "long" and "short" cuts 51–85% | 84.6, 51.4, 63.6% | R/so7_wording/*/wording.csv | MATCH |
| 3 | Abstract | nine wordings | 9 wordings, hour first lower in all 27 pairs | R/so5, R/so7 | MATCH |
| 4 | Abstract | 86–91% in the main prompt | 85.7, 91.5, 90.2% | R/final | MATCH |
| 5 | Abstract | one window of four layers removes 61–83% | 67.3, 60.9, 82.9% | R/lw1/*/lw1_heldout.csv | MATCH |
| 6 | Abstract | whole-time −0.2 to +14.6 points | +3.2, +14.6, −0.2 | R/mech_e3/*/e3d_knockout.csv | MATCH |

### Introduction

| # | Where | Paper | Recomputed | Raw file | Verdict |
|---|---|---|---|---|---|
| 7 | §1, Fig. 1 | N = 7, H = 3 → 03:35; errors 07:15, 03:15 | arithmetic | none | MATCH |
| 8 | §1 | 11–37% | as row 1 | R/final | MATCH |
| 9 | §1 | 86–91% | 85.7–91.5 | R/final | MATCH |
| 10 | §1 | four layers, 61–83% | 60.9–82.9 | R/lw1 | MATCH |
| 11 | §1 | 11 for InternVL3-2B on dates | 10 swaps + 1 leak | R/battery/internvl3-2b/battery_text.csv | MATCH (but see P1) |
| 12 | §1 | probe 88.5–95.2%, four models, 480 clocks | refit: 95.2 (Qwen 3B), 92.9 (InternVL), 88.5 (Gemma); Qwen 7B 94.8 from summary only | probe_output/activations, internvl3_rerun_probe_results | MATCH (range ends verified) |
| 13 | §1 | right minute 2.5–10.2% in small models | 12/480 = 2.5, 19/480 = 4.0, 49/480 = 10.2 | probe index.csv files | MATCH |
| 14 | §1, §4.4 | 17.1% in Qwen2.5-VL-7B | replies not stored | qwen_prior/.../summary.txt only | NOT CHECKED |
| 15 | §1 | role errors 6–17% of wrong answers (500 clocks, six models) | 6.0–16.9% with the ±3 rule | R/<model>/results.csv | MATCH (definition unstated, P6) |
| 16 | §1 | 6–13% in small models | 6.0, 7.1, 12.5% | same | MATCH |

### Section 3 and Table 1

| # | Where | Paper | Recomputed | Raw file | Verdict |
|---|---|---|---|---|---|
| 17 | §3 | example N = 7, H = 3 → 03:35; (N mod 12) × 5; 1 to 12 | prompts and truth match | R/final | MATCH |
| 18 | §3 | 432 keys = 12 × 12 × 3 | 432, no duplicate or missing key | all runs | MATCH |
| 19 | §3 | 42 keys ambiguous, 390 scored | 36 + 6 = 42 | derived | MATCH |
| 20 | §3 | 36 keys with N = H left out, 396 | 36, 396 | R/lookalike | MATCH |
| 21 | §3 | three families, two sizes | 6 models in logs | match_* logs | MATCH |
| 22 | §3 | Qwen-7B 6 of 390 | 6 | R/final/qwen2.5-vl-7b | MATCH |
| 23 | §3 | repetition penalty 1.0 for all models | Qwen probe runs used 1.05 | probe.py, index.csv date | MISMATCH (P7) |
| 24 | §3 | at most 32 new tokens for text prompts | JSON cells used 64 | run configs | MISMATCH (P7) |
| 25 | §3 | InternVL3-8B 128, Gemma-12B 256 | 128, 256 | run configs | MATCH |
| 26 | Table 1 | layers 36, 28, 34, 28, 28, 48 | same | run logs and gate files | MATCH |
| 27 | Table 1 | precision column; "bf16 in two runs" | matches the "Loading ... in" lines (R3 photos, BAT-3) | match_*/logs | MATCH |
| 28 | §3 | at most 24 new tokens in blocked runs | 24 | run configs, code | MATCH |
| 29 | §3 | one draw per key; ten in follow-up | 1; 10 | code, R/so6 | MATCH |
| 30 | §3 | 95%, 10,000 resamples | 10,000 | code | MATCH |
| 31 | §3 | pre-registered 2026-11-05 | commit 2ce9035, 2026-11-05 | git | MATCH |
| 32 | §3 | 75 dated entries, numbered to sixtieth | 75 lines start with a date; sixtieth is last | PREREG_MECHANISM.md | MATCH (reviewer item 10) |
| 33 | §3 | Holm over three | 3B, 2B, 7B; no verdict changes | log | MATCH |

### Section 4.1 and Table 2

| # | Where | Paper | Recomputed | Raw file | Verdict |
|---|---|---|---|---|---|
| 34 | §4.1 | 42, 117, 143 of 390 | same | R/final | MATCH |
| 35 | §4.1 | Qwen-7B 6 with 32 tokens | 6 | R/final | MATCH |
| 36 | §4.1 | 8B 2 leaks, Gemma-12B 16, of 432 | 2, 16 | R/<model>/conversion_test.csv | MATCH |
| 37 | §4.1 | full swaps 35 of 42, 129 of 143 | same | R/final | MATCH |
| 38 | §4.1 | 70 of 117 one-way; 44 swaps | 70, 44 | R/final | MATCH |
| 39 | §4.1 | B removes 85.7, 91.5, 90.2% | same | R/final | MATCH |
| 40 | §4.1 | CIs 66.7–100.0, 83.5–98.1, 84.3–95.4 | 66.7–100.0, 83.2–98.1 (83.1–83.5 over 8 seeds), 84.2–95.3 | R/final | MATCH |
| 41 | §4.1 | minute 64.4→85.2, 49.5→75.7, 32.4→52.1% | 64.35→85.19, 49.54→75.69, 32.41→52.08 | R/final | MATCH |
| 42 | §4.1 | hour 86.3→97.7, 86.8→97.2, 41.7→81.2% | same to rounding | R/final | MATCH |
| 43 | §4.1 | whole 274→366, 212→316, 119→213 | same | R/final | MATCH |
| 44 | Table 2 | A 42 / 117 / 143 / 6 | same | R/final | MATCH |
| 45 | Table 2 | B 6 / 10 / 14 / 0 | same | R/final | MATCH |
| 46 | Table 2 | C′ 6 / 21 / 4 / 0 | same | R/final | MATCH |
| 47 | Table 2 | D′ 0 / 2 / 0 / 0 | same | R/final | MATCH |
| 48 | Table 2 | E 6 / 46 / 23 / 0 | same (correct minute = N) | R/lookalike | MATCH |
| 49 | Table 2 | F 2 / 4 / 0 / 0 | same | R/lookalike | MATCH |
| 50 | Table 2 | A″ 23 / 85 / 59 / 5 | same | R/wd1 | MATCH |
| 51 | Table 2 | B″ 1 / 6 / 12 / 0 | same | R/wd1 | MATCH |
| 52 | Table 2 caption | 396-key E 10 / 51 / 23 / 0, F 3 / 7 / 0 / 0 | same | R/lookalike | MATCH |
| 53 | §4.1 | C′ keeps 14, 18, 3% | 14.3, 17.9, 2.8 | R/final | MATCH |
| 54 | §4.1 | E keeps 14, 39, 16% (390 keys) | 14.3, 39.3, 16.1 | R/lookalike | MATCH |
| 55 | §4.1 | ×5 anyway 305, 257, 45 of 396 | same | R/lookalike | MATCH |
| 56 | §4.1 | A″ keeps 55, 73, 41% | 54.8, 72.6, 41.3 | R/wd1 | MATCH |
| 57 | §4.1 | 29, 72, 74 vs 26, 74, 77 of 130 | same | R/so7 | MATCH |
| 58 | §4.1 | four paraphrases, only Gemma | only Gemma meets rule | R/so5 | MATCH |
| 59 | §4.1 | without "long"/"short": 4, 36, 28 | same | R/so7 | MATCH |
| 60 | §4.1 | 6–38 of 130 with another lead-in | 10, 13, 28 and 6, 30, 38 | R/final | MATCH |
| 61 | §4.1 | nine wordings; removes 74–97% where count ≥ 10 | 74.4–97.0 | R/so5, R/so7 | MATCH |
| 62 | §4.1 | K in minute slot 5, 2, 3 vs 4, 2, 6 expected | same | R/recency | MATCH |
| 63 | §4.1 | hour number still there 53, 115, 108 | same | R/recency | MATCH |
| 64 | §4.1 | 35/54, 44/50, 129/186 vs 7/333, 70/334, 13/144 | same | R/final | MATCH |
| 65 | §4.1 | Qwen2.5-3B 107, Instruct 119, vs 42 | same | R/base_llm/base_llm_raw.csv | MATCH |
| 66 | §4.1 | hour first removes 93.5%, 91.6% | same | same | MATCH |
| 67 | §4.1 | 1.5B-Instruct 71 and 12; 323 and 366 parsed; base none in 32 | same; 0 parsed | same | MATCH |

### Section 4.2 and Table 3

| # | Where | Paper | Recomputed | Raw file | Verdict |
|---|---|---|---|---|---|
| 68 | §4.2 | rule: 30%, 4 points, 2 points | as in log Section 4 | log | MATCH |
| 69 | Table 3 | leaks 40→13 (44), 117→28 (113), 131→25 (137), 6→2 (5) | same | R/mech_e3/*/e3d_knockout.csv | MATCH |
| 70 | Table 3 | minute +9.3 [5.8, 13.0], +22.5 [17.4, 27.5], +21.3 [16.0, 26.6], +1.4 [0.5, 2.5] | same | same | MATCH |
| 71 | Table 3 | random −0.9, +3.0, −1.4, 0.0 | same | same | MATCH |
| 72 | Table 3 | verdicts | follow from rule | same | MATCH |
| 73 | Table 3 caption | 432; 48 unparsed, same under block; +24.0 on 384; InternVL fp16 | same | same, logs | MATCH |
| 74 | §4.2 | cuts 67.5, 76.1, 80.9% | same | same | MATCH |
| 75 | §4.2 | +3.0 above 2; ten draws all up, mean 3.2; hour block 22.5 | +3.22, 10 of 10 | R/so6 | MATCH |
| 76 | §4.2 | Qwen-7B +1.4, needs 4 | +1.4 | R/mech_e3 | MATCH |
| 77 | §4.2 | vs random +10.2 [7.2, 13.4], +19.4 [14.4, 24.5], +22.7 [17.4, 28.0] | same (low end of third 17.4–17.6) | same | MATCH |
| 78 | §4.2 | whole +3.2, +14.6, −0.2 (274→288, 212→275, 118→117) | same | same | MATCH |
| 79 | §4.2 | reverse block −53.5 [46.8, 60.0], −42.6 [37.0, 48.4] | 53.47 [46.8, 60.2], 42.59 [36.8, 48.4] | same | MATCH |
| 80 | §4.2 | Gemma reverse changed 39.8%, bar 50% | 39.8% | R/mech_e3_Nblock | MATCH |
| 81 | §4.2 | swaps 34→1, 42→0, 118→3 | same | R/mech_e3_roleiso | MATCH |
| 82 | §4.2 | whole +10.6, +21.1, +22.7 | same | same | MATCH |
| 83 | §4.2 | Gemma random controls −5.5, −6.5; 384 keys | same | same | MATCH |
| 84 | §4.2 | two runs: one uninterpretable, one mixed | follows from rules | R/slot_order* | MATCH |
| 85 | §4.2 | JSON 35–48% (hour key first), 24–31% (minute first) | same | R/slot_order_json | MATCH |
| 86 | §4.2 | 90 vs 42, 137 vs 117 | same | R/slot_order | MATCH |

### Section 4.3, Figure 2, Table 4, Figure 3 text

| # | Where | Paper | Recomputed | Raw file | Verdict |
|---|---|---|---|---|---|
| 87 | §4.3 | windows 24–27 of 36, 20–23 of 28 (fewest errors) | 16 and 37, the minima | R/mech_e3 | MATCH |
| 88 | §4.3 | Gemma 20–23 of 34: 34 of 390 | 34 | R/lw1/gemma-3-4b-it/lw1_discovery.csv | MATCH |
| 89 | §4.3 | other non-overlapping windows 125–145; 18 and 22 give 73, 81 | same | same | MATCH |
| 90 | Fig. 2, §4.3 | 390 keys; 4-layer windows | same | same | MATCH |
| 91 | §4.3 | three lead-ins, 432 keys, 390 scored | same | R/lw1 | MATCH |
| 92 | §4.3 | rule: half; CI above 0; at most 2 points | as in entry 39 | log | MATCH |
| 93 | Table 4 | no block 49 / 110 / 170 | same | R/lw1 | MATCH |
| 94 | Table 4 | all layers 18 / 33 / 26 | same | same | MATCH |
| 95 | Table 4 | window 16 / 43 / 29 | same | same | MATCH |
| 96 | Table 4 | random 49 / 109 / 171 | same | same | MATCH |
| 97 | Table 4 | share 67.3 [49.0, 85.4], 60.9 [48.0, 73.9], 82.9 [76.4, 89.2] | 67.35 [49.1, 85.4]; 60.91 [48.0–48.7, 73.5–74.0]; 82.94 [76.2, 89.1] | same | MATCH |
| 98 | Table 4 | window − random +5.3 [2.8, 7.9], +15.3 [11.3, 19.4], +26.9 [22.0, 31.7] | +5.32 [2.8, 8.1], +15.28 [11.1, 19.4], +26.85 [22.2, 31.7] | same | MATCH |
| 99 | Table 4 | random − none −0.2, −0.5, +0.2; verdicts | same | same | MATCH |
| 100 | Table 4 caption | cluster [2.3, 8.6], [9.7, 21.1], [21.3, 32.2] | [2.3, 8.6], [9.7, 21.3], [21.3, 32.2] | same | MATCH |
| 101 | §4.3 | 61–83%, within about 9 points, at most 0.5 | gaps +4.1, −9.1, −1.8 | same | MATCH |
| 102 | §4.3 | ten draws; 0 of 60 | 0 of 60 | R/so6 | MATCH |
| 103 | §4.3 | whole 274→285, 214→271, 136→139 | same | R/lw1 | MATCH |
| 104 | §4.3 | 94 of the 110 still wrong | 94 of 110 on 390 keys | R/lw1 | MATCH (reviewer item 8) |
| 105 | §4.3 | sizes 1, 2, 4, 6, 8 | same | R/window_sweep | MATCH |
| 106 | §4.3 | Gemma 82.9 at four; 82.4 at six and eight | same | same | MATCH |
| 107 | §4.3 | InternVL 53.6% with layer 22; Qwen 59.2% with two | 53.64, 59.18 | same | MATCH |
| 108 | §4.3 | +8 points (67.3 at six), +12 (65.5 at eight) | 8.2, 11.8 | same | MATCH (reviewer item 7) |
| 109 | §4.3 | layers 26–29: 63.3 vs 67.3% | 63.27 | same | MATCH |
| 110 | §4.3 | random −2.9% to +3.6% | −2.94 to +3.64 | same | MATCH |
| 111 | §4.3 | Instruct 117→22, 28; random 119, 113 | same | R/so4_lm_block | MATCH |
| 112 | §4.3 | minute +11.1 [5.8, 16.7] | +11.11 [5.8, 16.4] | same | MATCH |
| 113 | §4.3 | base 108→26, 56; +1.9 [−1.9, 5.6] | 108, 26, 56; +1.85 [−1.85, 5.8] | same | MATCH |
| 114 | Fig. 3 caption | sizes; 390 keys; layers 14–28 | same | log, R/window_sweep | MATCH |

### Section 4.4

| # | Where | Paper | Recomputed | Raw file | Verdict |
|---|---|---|---|---|---|
| 115 | §4.4 | small models 97–100% correct | 97.3–100% per task and order | R/battery | MATCH |
| 116 | §4.4 | 0–1 swaps and copies, 11 on dates | same | R/battery | MATCH |
| 117 | §4.4 | floor 20 | entry 25 | log | MATCH |
| 118 | §4.4 | smoke gate skipped 5 of 8 | only 3 result files exist | R/final | MATCH |
| 119 | §4.4 | money 48 and 27 of 272 | same | final_money.csv | MATCH |
| 120 | §4.4 | 100 components, 5 folds, 12-way, 480 clocks, chance 8.3% | code; 40 clocks per class | probe code, index.csv | MATCH |
| 121 | §4.4 | 88.5–95.2% | as row 12 | activations | MATCH |
| 122 | §4.4 | 2.5–10.2% | as row 13 | index.csv | MATCH |
| 123 | §4.4 | 6–17%; 6–13% | as rows 15–16 | results.csv | MATCH (P6) |
| 124 | §4.4 | 6.0–15.2% of all images; 95th percentile 2.0–3.4% | same | results.csv | MATCH |
| 125 | §4.4 | Qwen 42→65, InternVL 72→64 | same | describe files | MATCH |
| 126 | §4.4 | Gemma 30→34 | **32→44** | describe files | MISMATCH (P4) |

### Conclusion and Limitations

| # | Where | Paper | Recomputed | Raw file | Verdict |
|---|---|---|---|---|---|
| 127 | §5 | "the one confirmatory success" | Table C1 has more | Table C1, log | MISMATCH (P3) |
| 128 | Lim. | small models 2B–4B; one small model per family | yes | Table 1 | MATCH |
| 129 | Lim. | two of three families share Qwen2.5; block on 3B, one of two | yes | R/so4 | MATCH |
| 130 | Lim. | only one confirmatory test in main text | yes | log | MATCH |
| 131 | Lim. | one draw per key; ten further | yes | R/so6 | MATCH |
| 132 | Lim. | two models ×5 when not needed | yes | R/lookalike | MATCH |
| 133 | Lim. | fp16 for Table 3; bf16 for Tables 2, 4, role isolation | yes | logs | MATCH |
| 134 | Lim. | 128 and 256 vs 32 | yes | run configs | MATCH |
| 135 | Lim. | JSON lowered to 24–48% | 24–48 | R/slot_order_json | MATCH |
| 136 | Lim. | 432 = 144 pairs × 3 | yes | all | MATCH |

### Appendix A (Table A1)

| # | Where | Paper | Recomputed | Raw file | Verdict |
|---|---|---|---|---|---|
| 137 | Table A1 and caption | every sentence, clause, example and lead-in (N = 7, H = 3, minute 35, "1 to 12", ×5) | stored prompts identical, 0 differences | R/final, lookalike, wd1 | MATCH |

### Appendix B and Table B1

| # | Where | Paper | Recomputed | Raw file | Verdict |
|---|---|---|---|---|---|
| 138 | App B | entries 52 and 53, 2026-12-21 | yes | log | MATCH |
| 139 | App B | 432 keys, 390 scored; A 432/432 identical | same | R/slot_order* | MATCH |
| 140 | App B | S2 parsed 75.5, 67.1% (bar 80); Gemma smoke 4 of 10; S1 100% | same | R/slot_order | MATCH |
| 141 | App B | Gemma parsed 88.9, 99.3, 99.8%; four unparsed JSON | same | R/slot_order_json | MATCH |
| 142 | App B | overlap 7/10, 33/33, 33/44; hour-first only 13, 8, 19 | same | R/slot_order_json | MATCH |
| 143 | Table B1 | A 42 / 117 / 143 | same | R/slot_order_json | MATCH |
| 144 | Table B1 | S1 90 (214%), 137 (117%) | same | R/slot_order | MATCH |
| 145 | Table B1 | S2b 10 (24%), 33 (28%), 44 (31%) | same | R/slot_order_json | MATCH |
| 146 | Table B1 | S3 20 (48%), 41 (35%), 52 (36%) | same | R/slot_order_json | MATCH |
| 147 | Table B1 caption | ≤ 30%, ≥ 50%, 2 of 3; mixed | as entry 53; follows | log | MATCH |

### Appendix C (Table C1 and Precision)

| # | Where | Paper | Recomputed | Raw file | Verdict |
|---|---|---|---|---|---|
| 148 | Transplant | 122 clocks; 57.4% vs 70.5%; −13.1; mixed; rule 40% and ±15 | same | e3e_transplant.csv | MATCH |
| 149 | Transplant | interval [−23.8, −3.3] | per clock: same; clustered: [−33, +7] | same | MISMATCH (P5) |
| 150 | Swap patching | 1 nat; 11 of 12 and 8 of 9 layers; supported | same | e3b_swap.csv | MATCH |
| 151 | Restoration | 52.8% (16.7%), 1 of 48, layer 21; 48.8% (23.8%); rule 50% and 25 | same (19 of 36 wrong runs) | e3c_restoration.csv | MATCH |
| 152 | Hour 12 | gap 33.0→37.6, 21.6→7.7, 40.0→23.4; within 10 | same | e3f_forms.csv | MATCH |
| 153 | Image block | differs 6.7 and 12.5, bar 5; invalid | 6.71, 12.50 | e1_trials.csv | MATCH |
| 154 | Image patching | 100 pairs; 5 points; +10.0; 1 to 4; includes zero | same at layers 0 and 14 | e2_trials.csv | MATCH |
| 155 | P1 | ≤ 20% in 7 cells; 0.2–5.4% | same | R/<model>_s1_thin, _s2_ticks | MATCH |
| 156 | P2 | 6 of 6 | signs match | conversion_test_s*.csv | MATCH |
| 157 | P3 | 5 points; +0.2 thin, +9.0 with ticks | +0.23, +9.03 | same | MATCH |
| 158 | P3 | interval [+3.7, +14.3] | per key [3.7, 14.4]; clustered [2.5, 15.3] | same | MISMATCH (P5) |
| 159 | P4 | ≤ 74.4; 84.4→19.2% | 84.38→19.17 | describe.csv | MATCH |
| 160 | P5 | 70%; 5 of 6; 45, needed 54 | same | conversion_test_s*.csv | MATCH |
| 161 | P6 | 500 photos; 10%, 25%; 0.4–3.6%; 17.6, 16.0 | same | R/<model>_photos | MATCH |
| 162 | Precision | 49.5, 49.8, 50.9% | 49.54, 49.77, 50.93 | final, e3d, roleiso | MATCH |
| 163 | Precision | +14.6 fp16, +13.9 bf16 | +14.6, +13.89 | e3d, roleiso | MATCH |

### Appendix D (Tables D1–D4)

| # | Where | Paper | Recomputed | Raw file | Verdict |
|---|---|---|---|---|---|
| 164 | App D | entries 55–59, results 60, 2026-12-29, run once | yes | log, run files | MATCH |
| 165 | App D | 426 (Instruct), 431 (base) of 432 | same | R/so4 gate | MATCH |
| 166 | App D | rules: 10, half, half, 3 of 4 | entry 57 (also needs 80% parsed; all parsed) | log | MATCH |
| 167 | D1 A | 26→2, 74→5, 77→9 | same | R/so5, so7 | MATCH |
| 168 | D1 P1 | 4→2, 31→4, 46→6 | same | R/so5 | MATCH |
| 169 | D1 P2 | 1→0, 13→3, 28→4 | same | R/so5 | MATCH |
| 170 | D1 P3 | 7→0, 15→2, 39→10 | same | R/so5 | MATCH |
| 171 | D1 P4 | 29→1, 66→2, 83→3 | same | R/so5 | MATCH |
| 172 | D1 W1 | 4→1, 36→4, 28→4 | same | R/so7 | MATCH |
| 173 | D1 W2 | 29→3, 72→4, 74→11 | same | R/so7 | MATCH |
| 174 | D1 W3 | 26→3, 70→4, 69→13 | same | R/so7 | MATCH |
| 175 | D1 P1N | 4→1, 43→6, 47→8 | same | R/so7 | MATCH |
| 176 | D1 wordings and caption | sentences; 130 keys; all parsed | identical; 0 unparsed | R/so5, so7 | MATCH |
| 177 | Lead-in | 26, 10, 6; 74, 13, 30; 77, 28, 38; of 130 | same | R/final | MATCH |
| 178 | Lead-in | Gemma 96 of 144 parsed | 96 | R/final | MATCH |
| 179 | Recency | K in hour slot 8, 32, 6 vs 1, 0, 1 | same | R/recency | MATCH |
| 180 | Recency | 69.4% parsed; half of A; verdicts | 300/432 | R/recency | MATCH |
| 181 | D2 Qwen | 432/42/4; 432/53/5; 432/15/3 | same | R/recency | MATCH |
| 182 | D2 InternVL | 432/117/2; 432/115/2; 432/79/3 | same | R/recency | MATCH |
| 183 | D2 Gemma | 384/143/6; 300/108/3; 365/85/7 | same | R/recency | MATCH |
| 184 | D3 text | 432 keys; layers 24–27 of 36 | same | R/so4 | MATCH |
| 185 | D3 no block | 117, 87; 108, 104 | same | R/so4 | MATCH |
| 186 | D3 hour all | 22, 135; 26, 112 | same | R/so4 | MATCH |
| 187 | D3 random all | 119, 89; 106, 104 | same | R/so4 | MATCH |
| 188 | D3 window | 28, 128; 56, 96 | same | R/so4 | MATCH |
| 189 | D3 random window | 113, 84; 109, 105 | same | R/so4 | MATCH |
| 190 | D3 reverse | 175, 34; 138, 40 | same | R/so4 | MATCH |
| 191 | D3 rules and caption | verdicts; leaks 63→20, 25→22 | same | R/so4 | MATCH |
| 192 | D4 text | bar 2 points; 5 of 6 | 5 of 6 | R/so6 | MATCH |
| 193 | D4 all, Qwen | 42, 13, 42.6 (40–44), −0.8 | same | R/so6 | MATCH |
| 194 | D4 all, InternVL | 117, 28, 111.8 (109–117), +3.2 | same | R/so6 | MATCH |
| 195 | D4 all, Gemma | 141, 26, 140.9 (136–146), −0.9 | same | R/so6 | MATCH |
| 196 | D4 window, Qwen | 49, 16, 47.8 (47–50), −0.2 | same | R/so6 | MATCH |
| 197 | D4 window, InternVL | 110, 43, 109.9 (107–112), −0.3 | same | R/so6 | MATCH |
| 198 | D4 window, Gemma | 170, 29, 172.5 (169–176), −0.2 | same | R/so6 | MATCH |

**Same number in different places:** 11–37, 86–91, 61–83, 88.5–95.2, 2.5–10.2, 17.1, 6–17, 6–13, 42/117/143 and the Table D4 "real block" counts agree everywhere. **Ranges:** 11–37 (three small, cell A), 61–83 (three small, window), 86–91 (three small, B), 51–85 (three small, W1), 35–48 and 24–31 (three small, JSON), 88.5–95.2 (four probe models), 2.5–10.2 (three small) and 6–17 (six) each cover exactly the models stated.

## 5. Method, pre-registration and data cleanliness

### 5.1 Section 3 against the code

| Statement | Code | Result |
|---|---|---|
| Block starts at the first generated colon; rows = colon and later | `mech_lib.greedy_generate_blocked` | correct |
| Keys = all tokens of the hour number with the space before it | `TextPrompt._find_spans` | correct |
| All heads of the chosen layers | 4-D additive mask | correct |
| Block cannot change the hour slot | replies compared, every blocked cell | correct (the few differences are malformed minutes such as "8:1") |
| Random control = same number of question tokens, one draw per key | `rand_positions`: tokens from "What time" on, last five excluded | correct |
| Reverse block blocks the minute number | `d_cells`, N span | correct |
| Role isolation | `greedy_generate_role_blocked` | correct |
| No key-value cache, 24 tokens, in blocked runs and baselines | code | correct; the window sweep computes the unblocked prefix once per key, also without cache |
| Precision per model and run | load log lines | correct. `run_config.json` files of `conversion_test.py` and `text_only_v2.py` always say float16, wrong for Gemma (already in the 35th entry) |
| Penalty 1.0, 32 tokens | run configs, probe code | two exceptions (P7) |
| Bootstrap clustered over (N, H) | code | two unstated exceptions (P5) |
| Layer counts | run logs | correct |
| Image probe (§4.4) | refit from stored activations | reproduces; InternVL's best-R² layer is layer 2 |
| Keys and number of clocks | files | 432 keys; 500 image clocks; 480 probe and describe clocks |

**Own parser against the project's:** 451,395 stored replies, no difference. **Own scoring against the project's:** one difference (`img_rb`, P4). The description transplant interval uses one cluster per clock (`mech_e3.py`, `cl = np.arange(len(g))`), as the code intends, but not as Section 3 says.

### 5.2 Pre-registration

| Test in the paper | Entry | In git before run | Rule matches paper | Verdict follows | Label |
|---|---|---|---|---|---|
| All-layer block (3B, 2B, 7B) | plan §4, fourth of 11-06 | yes | yes | yes | confirmatory |
| Reverse block (Qwen, InternVL) | plan §4 | yes | yes | yes | fine |
| Gemma all-layer block | 10th, 14th | yes | yes | yes | exploratory |
| Role isolation, Gemma reverse | 18th, 19th | **no, same commit as results** | yes | yes | exploratory |
| Styled clocks and photos P1–P6 | 9th | yes | yes | yes | P4 exploratory, rest confirmatory |
| Order flip and dates | 23rd | yes | not in paper | not in paper | (P2, P9) |
| Battery | 25th | yes | floor of 20 matches | yes | exploratory |
| 2 × 2, money, eggs, describe D-1 | 29th | yes | yes | yes (D-1 with 32→44) | exploratory |
| Look-alike | 32nd | yes | yes | yes | exploratory |
| Held-out window | 39th | yes | yes | yes | exploratory |
| Shared wording | 40th | yes | yes | yes | exploratory |
| Window sweep | 45th–47th, 50th | yes | none (no verdict) | n/a | post hoc |
| Text-only cells A, B | 51st | yes | none | n/a | post hoc |
| Slot order | 52nd, 53rd | yes | yes | yes | exploratory |
| Recency, LM block, paraphrases, draws, words | 55th–59th | yes | yes | yes | exploratory |
| Transplant, swap, restoration, hour 12 | plan §4 | yes | yes | yes | see reviewer item 13 |
| Image block, image patching | plan §5, §6 | yes | yes | yes | confirmatory, as stated |

"Before run" compares commit times with the time stamps of the downloaded run logs (read as UTC). **Counts:** 75 lines start with a date; the last numbered entry is the sixtieth.

**Left out of the paper:** the five rows in P9. Also not reported, without harm to any claim: the text-light image-patching control (rule met for InternVL3-2B), the three image-blocking hypotheses (the machinery check failed, so exploratory), and Qwen2.5-VL-3B being dropped from image patching (floor 0.093, needed 0.15).

One slip in the log, not in the paper: the entry that reports restoration for Qwen says "52.8% of 85 wrong runs"; the figure is 19 of 36.

### 5.3 Data cleanliness

- **Rows and keys:** every file behind a paper number has the expected rows, with no duplicate key, no missing key and no empty reply. Text files: 432 keys per cell (144 for the no-lead-in wording tests).
- **Unparsed replies:** Gemma-3-4B is the only model with many: cell A 48, B 47, C′ 81, D′ 10, E 53, A″ 31, B″ 34; recency 48 / 132 / 67; order flip 95. Base Qwen2.5-1.5B parses none. Elsewhere 0–2, except InternVL3-2B thin-hand images (27).
- **Prompts:** stored text is word for word as in Table A1 (final round, look-alike, wording-clause, slot-order cell A, text-only, base language models: 0 differences) and as in Table D1.
- **Baselines:** each blocked run is compared with a no-block cell from the same file and run. The ten-draw files reproduce their source intact and real-block replies 432 of 432.
- **Model and precision:** as in Table 1. InternVL3-2B is mixed fp16 and bf16 across analyses, as the paper states.
- **Superseded files:** `*_rp105*` files and `results/_sens_rp105/` (penalty 1.05), the first Gemma block run, smoke files and the first slot-order run are present and are not the source of any headline number, except that the first slot-order run is the source of S1, as the paper states.

## 6. What could not be checked

1. **Qwen2.5-VL-7B probe accuracy (94.8%) and final-answer rate (17.1%).** Activations and replies for the 480 clocks are not stored; only a summary file exists. 94.8 lies inside the reported range; 17.1 rests on that file alone.
2. **That entries 18–20 predate their run** (no separate commit).
3. **Outside records:** the OSF archive and its date.
4. **Smoke-gate replies** for the skipped money and eggs runs were not stored. Only the absence of result files was checked.
5. **Layer counts** were confirmed from run logs, not from the Hugging Face configuration files.
6. **Figures as drawn** (part 3), and numbers quoted from other papers (part 1).
