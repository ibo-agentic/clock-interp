# Novelty Check for "Numeric Role-Binding, Not Perception, Drives Analog-Clock Errors in Small VLMs" (ACL 2027)

*DeepResearch report, run 2026-11-14. Saved for reference while writing. Every paper below must be verified (arXiv or venue page) before it is cited.*

**Bottom line: I found no paper that reports your core result. In your setting the hour value leaks into the minute slot of a clock reading, the same leak appears with text-only prompts, and blocking attention from the minute-answer positions to the hour-number tokens fixes it. That specific claim is new. Each surrounding piece, however, has close 2025–2026 precedent that you must cite and set yourself apart from:**
- **hand-role confusion;**
- **failures where the right answer can be read from hidden states but is not used;**
- **repairing binding errors by intervening on attention;**
- **image effects that differ by model.**

**Claims 1 and 3 are your strongest. Claims 2 and 4 are only partly new, and reviewers are most likely to call them "already known" or underpowered.**

## TL;DR

- **Claim 1 is partly new. Claim 3 is new for this problem, though the method has precedent. Claim 2 is partly new and weak. Claim 4 is partly new, and an Aug 2026 preprint already reaches a similar conclusion.** Your defensible core is the text-only reproduction plus the causal attention-block fix.
- **The biggest threats:**
  - Choi et al. 2026 (TickTockVQA/Swap-DPO) already names hour–minute hand confusion.
  - "Legible Failures" (Sep 2026) and "Attention Deficits" (Feb 2026) already show that the correct binding can be read from hidden states while the model outputs the wrong one, and both repair it causally.
  - EXCISE (Oct 2026) already shows that knocking out attention to a distractor restores answers.
  - Wang & Xu (Aug 2026) already show that how visual information reaches the answer differs by model, and not by size, in Gemma-3, Qwen2.5-VL and InternVL3.
- **Frame the paper as "a numeric role-binding failure in the language backbone, localized and causally repaired."** Avoid "clock reading is hard" and "VLMs know more than they say"; both framings are now crowded.

## Claims checked (as stated in the request)

1. Binding, not perception: minute angle linearly decodable (R² 0.94–0.98); hour value leaks into the minute slot; reproduced text-only; one-hand prompts solved.
2. The leak shrinks with scale in three families (2–16 vs 40–132 of 432).
3. Blocking minute-position → hour-token attention (late-middle layers) removes 68–81% of leaks, raises accuracy by up to 22 points; random-span control changes accuracy by −0.9 / +3.0 / −1.4 points (Qwen2.5-VL-3B / InternVL3-2B / Gemma-3-4B).
4. The image effect on binding is model-specific, not size-determined.

## Verdict per claim

| Claim | Verdict | Reason |
|---|---|---|
| 1 | **Partly new** | Hand-role confusion is documented in behavioral studies (Choi et al. 2026; Fu et al. 2025). "Encoded but not used" is a well-established pattern (Legible Failures; Attention Deficits; Shkolnikov 2026; Wang & Xu 2026). No paper shows the one-directional numeric leak (hour value → minute slot). None shows the text-only reproduction, which removes vision from the explanation. Both of those are new. |
| 2 | **Partly new, low value** | Better binding with scale is expected. Feng & Steinhardt find binding IDs only in "sufficiently large" models, and in Legible Failures Qwen2.5-14B is near ceiling. New only as a clock-specific measurement; reviewers will read it as confirmation. |
| 3 | **New for this problem; method has precedent** | Attention knockout comes from Geva et al. 2023. Attention interventions that repair errors appear in EXCISE (Oct 2026), Attention Deficits, Sandoval 2025 and Wang & Xu 2026 (EXCISE blocks attention to a distractor sentence; Attention Deficits ablates one "misbinding" head; Sandoval transplants attention patterns; Wang & Xu knock out one head to reopen the path from encoded information to the answer). None targets numeric slot binding, and none covers three VLM families with both text-only and image inputs. |
| 4 | **Partly new** | Wang & Xu (arXiv, Aug 2026) report that whether visual information reaches the answer differs by model within the same families (Qwen2.5-VL, InternVL3, Gemma-3 4B/12B/27B), concluding that "family is not a sufficient predictor." Your measurement (the image's effect on a binding leak) is new; the qualitative conclusion is not. |

## Key findings by question

### Q1. Numeric binding / role-assignment failures with causal interventions

Nothing found showing a number written into the wrong slot of a structured answer and then repaired causally. Closest work:

- **Legible Failures** (Ravulapalli, Chadha, Hari; arXiv:2609.11216, 10 Sep 2026, preprint). Entity-to-obligation binding, 16 checkpoints incl. Qwen2.5-3B/7B/14B. On wrong trials a linear probe recovers the correct binding at +0.196 above the 1/K baseline. Steering the residual stream toward the probe-decoded binding raises accuracy on all eight tested models (mean +0.168). Closest analogue to "decodable but misbound"; bindings are words, not numbers; fix is steering, not attention blocking.
- **Attention Deficits in Language Models** (Karim et al.; arXiv:2602.19239, 22 Feb 2026, preprint). Two keys / two values; most errors are "Stage 2B" (picks the competing value). In Qwen2.5-3B a final-layer probe recovers the correct value on 74% of error trials vs ~2% chance. Late attention layers restore bindings; late MLPs corrupt them. In Gemma-2-2b-it, ablating one "misbinding/interference" head (L25H2) improves the correct-vs-competitor margin by +0.508. Nearest precedent for the logic of claim 3; values are generic tokens, not numbers.
- **Qu & Gomes, "A Four-Stage Decomposition of Word-Problem Solving…"** (arXiv:2609.17804, 15 Sep 2026; accepted to Findings of EMNLP 2026). Operand-binding step at layer 40 of Llama-3.3-70B where attention heads move operand information into the answer prefix. Distractor failures are a corrupted operation plan, not operand confusion. Repair amplifies heads (0 → 0.51 accuracy on failed cases vs 0.19 for random heads). Cite as support and contrast.
- **Takagi, Minegishi, Kizawa, Sukeda, Yanaka, "Interpreting Multi-Attribute Confounding through Numerical Attributes in Large Language Models"** (arXiv:2511.04053, Nov 2025, preprint). Several numerical attributes share subspaces; irrelevant context shifts magnitude representations, more in smaller models (Llama 3.1 8B, Qwen2.5-3B). Representational background for the hour value contaminating the minute slot; also supports claim 2.
- **Dai, Heinzerling, Inui, "Representational Analysis of Binding in Language Models"** (EMNLP 2024). Ordering-ID subspace; intervening swaps which attribute is bound to which entity. Causal rebinding, not a numeric slot leak.

**How close:** medium–high on mechanism; low on content. None studies two numbers competing for typed slots like hour and minute.

### Q2. Mechanistic/causal analysis of clock, gauge or dial reading in VLMs (2025–Nov 2026)

No paper does causal analysis (patching or knockout) of clock reading.

- **Choi, Lee, You, Lee, "It's Time to Get It Right" (TickTockVQA + Swap-DPO)** (arXiv:2603.08011, 9 Mar 2026; v2 posted). 12K real-world clocks; VLMs "frequently confusing the hour and minute hands"; DPO with the hand-swapped time as rejected answer; Llama-3.2-11B reaches 46.22% full-time accuracy. No interpretability analysis.
- **Hu et al., "State Beyond Appearance" (TriSCA)** (arXiv:2604.26614, 2026, preprint). Probing Qwen3-VL-4B: same-time images under different viewpoints don't cluster (silhouette 0.0725 → 0.3409 after alignment training). Diagnoses perception; useful contrast.
- **Mueez et al., "Vision-Language Models for Analog Gauge Reading"** (arXiv:2608.17723, 18 Aug 2026, preprint). QLoRA fine-tuning on gauges; attention-rollout and blurred-patch maps; correlational only.
- **Fu et al., "Have MLLMs Really Learned to Tell the Time on Analog Clocks?"** (IEEE Internet Computing, Jul/Aug 2025; arXiv:2505.10862). Fine-tuned GPT-4.1 fails with thinner or arrow-tipped hands; "confuses the functions of the clock hands." Behavioral.
- **Saxena, Gema, Minervini, "Lost in Time"** (ICLR 2025 Workshop on Reasoning and Planning for LLMs; arXiv:2502.05092). ClockQA (62 clocks); errors point to parsing hand positions. Behavioral.
- **Benchmarks (motivation only):** MeasureBench (Lin et al., arXiv:2510.26865, Oct 2025); ClockBench (Safar, Sept 2025, technical report at clockbench.ai, not peer-reviewed; humans 89.1% vs best model 13.3% at launch).
- **Shkolnikov, "Do Foundation Models Know Geometry?"** (arXiv:2603.06459, Mar 2026, preprint). Probe reads hand-joint angles at 6.1° error vs 20.0° from text output. Human hands, not clock hands; already covers the generic "angle is decodable" point.

**Flagged as possible concurrent work:** the public GitHub repository ibo-agentic/clock-interp. *(This is the author's own repository.)*

### Q3. "Binding problem" papers in VLMs, and how this work differs

- **Campbell et al., "Understanding the Limits of VLMs Through the Lens of the Binding Problem"** (NeurIPS 2024; arXiv:2411.00238). Behavioral, cognitive-science framing; visual search, counting, scene description; interference between visual objects (feature combinations). GPT-4v/4o, Gemini, Claude. No interpretability, nothing on numbers as roles.
- **Assouel, Campbell, Bengio, Webb, "Visual Symbolic Mechanisms"** (arXiv:2506.15871, 2025, preprint). Spatial "position IDs" bind object features; binding errors track degraded position IDs; patching robust IDs helps.
- **Kang, Chen, Gkioxari, Perona, "Linear Mechanisms for Spatiotemporal Reasoning in VLMs"** (ICLR 2026; arXiv:2601.12626). Spatial IDs linearly bound to text activations; causal across LLaVA, Qwen, Gemma, InternVL.
- **Saravanan et al., "Investigating Mechanisms for In-Context Vision Language Binding"** (CVPR 2025 Workshop; arXiv:2505.22200). Image tokens and text description share binding IDs.

**Difference:** these bind objects to features. This work binds values to roles: two quantities go into two typed output slots with different conversion rules (hour = position, minute = position × 5). The failure persists without any image, so it is a symbolic slot-filling failure in the language backbone that the visual task exposes. Say this explicitly.

### Q4. Binding mechanisms in LLMs to cite; any fix by blocking attention?

- **Feng & Steinhardt, "How do Language Models Bind Entities in Context?"** (ICLR 2024; arXiv:2310.17191). Binding-ID vectors in sufficiently large models.
- **Dai, Heinzerling, Inui** (EMNLP 2024). Ordering IDs.
- **Gur-Arieh, Geva, Geiger, "Mixing Mechanisms"** (ICLR 2026; arXiv:2510.06182). Positional, lexical and reflexive binding signals combined.
- **Wu, Geiger, Millière, "How Do Transformers Learn Variable Binding in Symbolic Programs?"** (ICML 2025; arXiv:2505.20896). Variable binding with numeric constants, trained from scratch.
- **Follow-ups:** "A retrieval conditioned rebinding circuit for dynamic entity tracking" (arXiv:2606.08644, Jun 2026); "Cell-Based Representation of Relational Binding" (arXiv:2604.19052, Apr 2026).

**Attention as a repair (outside the binding-ID lineage):**
- **Geva et al., "Dissecting Recall of Factual Associations"** (EMNLP 2023): introduced attention knockout as an analysis tool.
- **EXCISE** (Hong, Son, Chung, Sung; arXiv:2610.35558, 26 Oct 2026): sets attention to a distractor sentence to −∞; accuracy returns near clean; method gains 16.7–22.8 points.
- **Sandoval, "Even Heads Fix Odd Errors"** (arXiv:2508.19414, Aug 2025): repairs "9.11 > 9.8" by transplanting attention patterns at layer 10.
- **Wang & Xu** (arXiv:2608.22916): knocking out one head (InternVL3-8B L27.H21) reopens the path from encoded spatial information to the answer.

### Q5. Small models failing arithmetic/composition from interference between two numbers

- **Stolfo, Belinkov, Sachan** (EMNLP 2023): mid-layer attention carries operands to the last token; late MLPs compute the result.
- **Zhang et al., "Interpreting and Improving LLMs in Arithmetic Calculation"** (ICML 2024; arXiv:2409.01659): <5% of heads attend to operands; tuning only them helps.
- **Nikankin et al., "Arithmetic Without Algorithms"** (arXiv:2410.21272, Oct 2024).
- **Mamidanna, Rai, Yao, Zhou, "All for One"** (arXiv:2509.09650, Sep 2025): operand-specific heads in Llama-3-8B; blocks attention edges with −∞ (method precedent for claim 3).
- **Baeumel, van Genabith, Ostermann, "The Lookahead Limitation"** (BlackboxNLP 2025; arXiv:2502.19981).
- **Qu & Gomes** (Findings of EMNLP 2026): argues against operand confusion for distractor failures.

**Gap:** none shows the wrong operand's value copied into a specific output slot and fixed by blocking that attention edge.

### Q6. Hand-role confusion besides TickTockVQA

- **Fu et al. 2025** (IEEE Internet Computing): hand-function confusion when hand shapes change.
- **Saxena et al. 2025**: errors attributed to parsing hand positions.
- **T.D. Inoue, Substack "How AIs Fail at Reading Clocks"** (blog, not a paper): separates perceptual extrapolation, hand-role identification and position-to-hour conversion; colouring hands removes role swaps. Not citable as peer work, but reviewers may know it.

**Distinguish explicitly:** Choi et al.'s errors are geometric hand swaps (3:30 read as 6:18; their swap-equivalence metric even counts these as correct). This work's error is a numeric role error that occurs without any image. Show a confusion matrix separating them.

## Table: most relevant papers

| # | Title | Authors | Year | Venue / arXiv | Method | Key finding | Overlap |
|---|---|---|---|---|---|---|---|
| 1 | It's Time to Get It Right (TickTockVQA, Swap-DPO) | Choi, Lee, You, Lee | 2026 | arXiv:2603.08011 | Dataset + SFT + DPO | Hour/minute hand confusion; Swap-DPO 46.22% | High |
| 2 | Legible Failures | Ravulapalli, Chadha, Hari | 2026 | arXiv:2609.11216 | Probes + steering, 16 LMs | Correct binding decodable on wrong trials; steering +0.168 | High |
| 3 | Attention Deficits in Language Models | Karim et al. | 2026 | arXiv:2602.19239 | Probes, patching, head ablation | Wrong-candidate binding errors; misbinding head ablation helps | High |
| 4 | Knowing Isn't Always Saying | Wang, Xu | 2026 | arXiv:2608.22916 | Direction patching, head knockout, 10 VLMs | Model-specific; family not a sufficient predictor | High (claim 4) |
| 5 | EXCISE | Hong, Son, Chung, Sung | 2026 | arXiv:2610.35558 | Attention knockout to distractors | Near-clean recovery; +16.7–22.8 points | Medium–High (claim 3) |
| 6 | A Four-Stage Decomposition of Word-Problem Solving | Qu, Gomes | 2026 | Findings of EMNLP 2026; arXiv:2609.17804 | Patching, head amplification | Operand-moving heads; plan corruption | Medium |
| 7 | Have MLLMs Really Learned to Tell the Time on Analog Clocks? | Fu et al. | 2025 | IEEE Internet Computing; arXiv:2505.10862 | Fine-tuning + OOD clocks | Hand-function confusion | Medium |
| 8 | State Beyond Appearance (TriSCA) | Hu et al. | 2026 | arXiv:2604.26614 | Probing + alignment training | Features organized by appearance, not state | Medium |
| 9 | Do Foundation Models Know Geometry? | Shkolnikov | 2026 | arXiv:2603.06459 | Linear probes | Probe 6.1° vs text 20.0° | Medium (claim 1) |
| 10 | Understanding the Limits of VLMs Through the Lens of the Binding Problem | Campbell et al. | 2024 | NeurIPS 2024; arXiv:2411.00238 | Behavioral | Interference between object representations | Medium (framing) |
| 11 | Visual Symbolic Mechanisms | Assouel, Campbell, Bengio, Webb | 2025 | arXiv:2506.15871 | Representation analysis, causal mediation | Position IDs; errors track degraded IDs | Medium |
| 12 | Linear Mechanisms for Spatiotemporal Reasoning in VLMs | Kang, Chen, Gkioxari, Perona | 2026 | ICLR 2026; arXiv:2601.12626 | Causal interventions on IDs | Spatial IDs shape location beliefs | Medium |
| 13 | How do Language Models Bind Entities in Context? | Feng, Steinhardt | 2024 | ICLR 2024; arXiv:2310.17191 | Causal interventions | Binding IDs in sufficiently large LMs | Medium |
| 14 | Mixing Mechanisms | Gur-Arieh, Geva, Geiger | 2026 | ICLR 2026; arXiv:2510.06182 | Counterfactual patching | Several binding signals combined | Medium |
| 15 | Interpreting Multi-Attribute Confounding through Numerical Attributes in LLMs | Takagi et al. | 2025 | arXiv:2511.04053 | PLS probing | Numerical attributes share subspaces; context shifts magnitudes | Medium |
| 16 | Dissecting Recall of Factual Associations | Geva et al. | 2023 | EMNLP 2023 | Attention knockout | Introduces knockout as a causal tool | Low–Medium (method) |
| 17 | Interpreting and Improving LLMs in Arithmetic Calculation | Zhang et al. | 2024 | ICML 2024; arXiv:2409.01659 | Patching, selective tuning | <5% of heads attend to operands | Low–Medium |
| 18 | Even Heads Fix Odd Errors | Sandoval | 2025 | arXiv:2508.19414 | Attention transplant | Repairs 9.11 > 9.8 | Low–Medium |
| 19 | How Do Transformers Learn Variable Binding in Symbolic Programs? | Wu, Geiger, Millière | 2025 | ICML 2025; arXiv:2505.20896 | Training + mechanistic analysis | Variable binding with numeric constants | Low–Medium |
| 20 | Lost in Time | Saxena, Gema, Minervini | 2025 | ICLR 2025 Workshop; arXiv:2502.05092 | Behavioral | Hand-position parsing errors | Low |

Also mentioned: Nooralahzadeh et al., "Arbitration Failure, Not Perceptual Blindness" (arXiv:2604.09364); Saravanan et al. (arXiv:2505.22200); Stolfo et al. (EMNLP 2023); Nikankin et al. (arXiv:2410.21272); Mamidanna et al. (arXiv:2509.09650); Baeumel et al. (arXiv:2502.19981); Mueez et al. (arXiv:2608.17723); MeasureBench (arXiv:2510.26865); arXiv:2606.08644; arXiv:2604.19052; ClockBench (technical report).

## Risks: what reviewers may call "already known"

1. **Hand confusion is known (Choi 2026; Fu 2025).** Report swap-type and leak-type errors separately; lean on the text-only result.
2. **Decodable-but-not-used is known.** Present the probe R² as a control that rules out perception, not a contribution.
3. **Attention knockout as a fix is known (EXCISE; Geva).** Differentiators: the specific route; the size-matched random control; three VLM families; text-only and image inputs. Add a reverse control (blocking minute-answer → minute-number tokens should hurt).
4. **Scale helps binding — expected.** Present claim 2 as supporting; note size is confounded with training data.
5. **Model-specific image effects already shown (Wang & Xu).** Report CIs or move claim 4 to an analysis section.
6. **"Is the text-only task the same task?"** Show the leaked value matches the hour number specifically, and that one-hand prompts with the same arithmetic succeed.
7. **Contemporaneity.** ARR: papers appearing less than 3 months before the deadline are contemporaneous and should be disregarded for novelty. With Jan 4, 2027, EXCISE (26 Oct 2026) falls inside; Wang & Xu, Mueez (Aug 2026), Legible Failures and Qu & Gomes (Sep 2026) fall outside and should be discussed. Check the current ARR call.

## Recommendations

- Lead with the text-only result and the causal fix; demote the probe R² to a control; move claims 2 and 4 to analysis sections.
- One sentence distinguishing objects-to-features binding (Campbell; Assouel; Kang) from values-to-roles binding.
- Cite Attention Deficits and Legible Failures as the closest mechanistic precedents.
- Compare against Swap-DPO: this intervention is training-free and localized.

## Suggested contribution statements

1. "We show that small VLMs' analog-clock errors are dominated by a numeric role-binding failure in the language backbone — the hour value is written into the minute slot even when hand positions are given as text — rather than by failed hand-angle perception."
2. "We localize this failure to attention from minute-answer positions to hour-number tokens in late-middle layers, and show that blocking only these edges removes 68–81% of leaks across three VLM families, whereas size-matched random blocks change accuracy by −0.9 / +3.0 / −1.4 points in the all-layer test (E3d) and by at most 0.5 points in the held-out layer-window test (LW1)."
3. "Unlike prior clock-reading work that treats hand confusion as a visual or data problem fixed by fine-tuning, we provide a training-free, causally validated account of how two in-context numbers compete for typed output slots."

*(Note added after the report: later analysis showed the repair is of the minute slot; full-answer gains are +3.2 / +14.6 / −0.2 points for Qwen-3B / InternVL3-2B / Gemma-4B. Contribution statements must be worded accordingly.)*

## Caveats

- Several comparators are unreviewed 2026 arXiv preprints; numbers may change.
- Details for EXCISE, Qu & Gomes and Sandoval came from a delegated check of their arXiv pages.
- ClockBench and the Inoue Substack are not peer-reviewed.
- Not finding a paper does not prove there is none. Search again in late December 2026 for "clock" with "binding" or "attention knockout".
