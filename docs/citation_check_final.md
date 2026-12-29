# Citation check of Clock-paper.docx (part 1 of the last review)

Date: 2026-12-29. Scope: only what the paper says about other papers.

**Version checked:** Clock-paper.docx saved 2026-12-29 22:12. It has Appendix C, Appendix D, 45 references and no pending tracked changes. pandoc is not installed, so the text was read from the .docx XML with a small script (insertions kept, deletions dropped).

**PDFs:** all 45 cited papers are in the folder and readable. Page numbers are PDF page numbers, not printed ones.

**Reading depth:** each claim was checked against the body of the paper (the sections, tables and appendix pages that bear on it). Not every paper was read cover to cover.

## Summary

No cited paper is missing or the wrong paper. Two statements are **WRONG** as written:

1. **S21, Kang et al.:** spatial IDs are written onto object words in early layers; the middle band is where those words change the answer.
2. **S04, Lin et al.:** cited for an explanation of hour–minute confusion, but Lin never discusses that confusion.

**Fix next, in order of risk** (my judgement of what a reviewer would catch):

| ID | Paper | Verdict | Problem |
|---|---|---|---|
| S29 | Kadir | PARTLY | they ask for many matched draws; our controls are of a different kind |
| S41 | Kadir | PARTLY | the wide spread is for steering, not masking |
| S08 | Choi | PARTLY | swapped times are not the only negatives; the authors call their gain substantial |
| S15 | Ravulapalli / Karim | TOO STRONG / PARTLY | "often" decodable; "attention favours recent values" |
| S16, S25 | groups | TOO STRONG | the summary sentence does not fit every paper it covers |
| S24 | Veikherman | TOO STRONG | a probe estimate stated as fact |
| S04 | Fu, Choi | PARTLY | 10:10 is about clock reading in general, not swapping |
| S13 | Wu | PARTLY | one small trained model, not language models in general |
| S06 | Saxena | PARTLY | "some models", not "often" |
| S01 | Lin | PARTLY | 30.2% is not "similarly" low |
| S09 | Yang | TOO STRONG | one failure example |

**Your extra checks:** Choi 2–6% holds. Choi "only slightly reduces" holds on their Table 3, against their own wording. Safar 13.3% and 89.1% hold. Fu (thickness, GPT-4.1, unusual hands) holds; Fu supports 10:10 only for clock reading in general. Lin and Saxena low accuracy holds; "default such as 10:10" holds for Lin, weaker for Saxena. All four Zhou points and all Huang points hold. Karim's recency link holds. Kadir is PARTLY in both places. Geva holds.

**Counting:** every paper–sentence pair has its own verdict below; all pairs not listed above or under WRONG are CORRECT.

## Sentence list

| ID | Where | Sentence starts | Papers |
|---|---|---|---|
| S01 | 1 Intro | "On real photographs, open models such as..." | Choi; Saxena; Lin |
| S02 | 1 Intro | "In one benchmark the best of 11 models..." | Safar |
| S03 | 1 Intro | "One recurring failure is confusion..." | Fu; Choi |
| S04 | 1 Intro | "So far this confusion has been explained..." | Fu; Lin; Choi |
| S05 | 1 Contributions | "And we show that blocking a direct attention path..." | Feng; Prakash; Gur-Arieh |
| S06 | 2 Clocks | "Benchmarks report low accuracy..." | Saxena; Lin |
| S07 | 2 Clocks | "Fu et al. (2025) observe it in GPT-4.1..." | Fu |
| S08 | 2 Clocks | "Choi et al. (2026) count answers..." | Choi; Cazzaniga |
| S09 | 2 Clocks | "Other work trains dedicated clock readers..." | Yang; Hu |
| S10 | 2 Clocks | "All of this work uses images; none asks..." | group (S06–S09) |
| S11 | 2 Binding | "Feng and Steinhardt (2024) argue..." | Feng |
| S12 | 2 Binding | "Later studies show that the order of mention..." | Dai; Prakash; Gur-Arieh |
| S13 | 2 Binding | "Binding also underlies variable tracking..." | Wu; Stolfo; Mamidanna |
| S14 | 2 Binding | "Order also shapes behaviour more broadly..." | Chen; Zhou |
| S15 | 2 Binding | "When binding fails, the correct value..." | Ravulapalli; Karim |
| S16 | 2 Binding | "These studies retrieve one queried value..." | group (S11–S15) |
| S17 | 2 Binding | "The closest study is Zhou (2026), who shows..." | Zhou |
| S18 | 2 Binding | "But Zhou studies which single fact..." and "Zhou also finds..." | Zhou |
| S19 | 2 Binding | "In concurrent work, Huang et al. (2026)..." | Huang |
| S20 | 2 VLMs | "VLMs make binding errors when several objects..." | Campbell |
| S21 | 2 VLMs | "Mechanistic work has found binding IDs..." | Saravanan; Assouel; Kang; Cui |
| S22 | 2 VLMs | "Binding visual agents and patients..." | Abtahi |
| S23 | 2 VLMs | "VLMs can also follow prior knowledge..." | Vo |
| S24 | 2 VLMs | "A related line of work shows..." | Wang & Xu; Veikherman |
| S25 | 2 VLMs | "These studies concern binding visual objects..." | group (S20–S24) |
| S26 | 2 Causal | "We rely on attention knockout..." | Geva; Meng |
| S27 | 2 Causal | "Attention knockout has also been used..." | Zhang et al. 2025 |
| S28 | 2 Causal | "Window knockout has recently been applied..." | Dehghan Tarzjani |
| S29 | 2 Causal | "...and Kadir and Sonntag (2026) show..." | Kadir |
| S30 | 3 | "We test three open VLM families..." | Bai; Zhu; Gemma Team |
| S31 | 3 | "InternVL3 builds on Qwen2.5 language models..." | Zhu; Bai |
| S32 | 3 | "To test whether the wrong minute comes..." | Geva |
| S33 | 3 | "Following calls to pre-register NLP studies..." | van Miltenburg |
| S34 | 3 | "...a Holm correction is applied..." | Holm |
| S35 | 4.1 | "In cell A the hour number is also the last..." | Karim |
| S36 | 4.1 | "Qwen2.5-VL-3B and InternVL3-2B build on..." | Bai; Zhu; Qwen Team |
| S37 | 4.2 | "Slot order therefore explains at most part..." | Tam |
| S38 | 4.4 | "This gap between what is encoded and..." | Zhang 2026; Nooralahzadeh |
| S39 | Limitations | "Like any attention knockout..." | Geva |
| S40 | Limitations | "Later parts of a model can also partly compensate..." | McGrath; Rushing & Nanda |
| S41 | Limitations | "The random controls in Tables 3 and 4..." | Kadir |

The abstract, Conclusion, captions, tables and Appendices A–D cite no paper. The abstract does say "prior work attributes their confusion … to vision or training data"; see S04.

## Findings per sentence

Verdict words: **CORRECT**, **TOO STRONG**, **PARTLY**, **WRONG**, **NOT FOUND**.

### S01. "On real photographs, open models such as Qwen2.5-VL-7B, InternVL3-8B and Gemma-3-12B give the correct time in only 2–6% of cases (Choi et al., 2026), and benchmarks of clocks and other dial instruments report similarly low accuracy (Saxena et al., 2025; Lin et al., 2025)."

- **Choi: CORRECT.** Table 1, full-time accuracy: Gemma3-12B 2.12, InternVL3-8B 2.20, Qwen2.5-VL-7B 6.04 (p3). The test set is COCO, Open Images and film frames (p9). Note: minute accuracy is scored "with a ±2 minute tolerance" (p6). The exact-match rate could only be lower, so "only 2–6%" holds.
- **Saxena: CORRECT.** "overall EM scores remain low" (p4). Its exact match is 0–22.6% on 62 clocks. It covers clocks and calendars, not other dials; the group wording carries this.
- **Lin: PARTLY.** "the best model achieving only 30.2% accuracy on the real-world set" (p2), across 26 instrument types. That is low, but not "similarly" low next to 2–6%.
- **New wording:** "…and benchmarks of clocks and other dial instruments also report low accuracy (Saxena et al., 2025; Lin et al., 2025)."

### S02. "In one benchmark the best of 11 models reached 13.3% accuracy at reading valid clock times, against 89.1% for people (Safar, 2025)."

- **Safar: CORRECT.** "Untrained humans reach 89.1% average accuracy … the top model out of 11 tested LLMs only reaches 13.3%" (p1); valid clocks, p4. Context: the 89.1% is an average of 5 people (p3).

### S03. "One recurring failure is confusion between the hour and the minute hand (Fu et al., 2025; Choi et al., 2026)."

- **Fu: CORRECT.** "the model confuses the functions of the clock hands" (p3).
- **Choi: CORRECT.** "most notably confusing the hour and minute hands" (p2).

### S04. "So far this confusion has been explained by vision or by training data: models may rely on hand thickness to tell the hands apart (Fu et al., 2025), real clocks can be ambiguous, and training images over-represent the 10:10 pose (Fu et al., 2025; Lin et al., 2025; Choi et al., 2026)."

- **Fu, hand thickness: CORRECT.** "leading it to overly rely on the thickness of the clock hands to determine their types" (p4). GPT-4.1 only, with thinner arrow hands.
- **Fu, 10:10: PARTLY.** "highly biased towards some specific times like for example 10:10" (p1). Fu gives this as why models fail to tell time in general, not why they swap hands.
- **Lin, 10:10: WRONG for this sentence.** "many models tend to answer “10:10” … This bias likely stems from training data" (pp19, 21). Lin never discusses hour–minute confusion (no such passage found). The 10:10 point is about a default answer.
- **Choi, 10:10: PARTLY.** "fixed times such as 10:10 [8], which can hinder models’ ability to generalize" (p2). This is about clock reading in general, and Choi cites another paper for it. Choi also says it reduced the over-representation of 10:10 in its own data (p4).
- **"real clocks can be ambiguous":** no citation of its own. Choi's "spatial ambiguity between hour and minute hands" (p7) and Yang's similar-length failure case (p8) would support it.
- **New wording:** "So far this confusion has been explained by vision or by training data: models may rely on hand thickness to tell the hands apart (Fu et al., 2025), and hands on real clocks can look alike (Yang et al., 2022; Choi et al., 2026). Clock reading more generally suffers from training images that over-represent the 10:10 pose (Fu et al., 2025; Lin et al., 2025)."

### S06. "Benchmarks report low accuracy on clocks and other dial instruments, and models often fall back to a default reading such as 10:10 (Saxena et al., 2025; Lin et al., 2025)."

- **Lin: CORRECT.** "many models tend to answer “10:10” when reading clock times" (p19). The share varies a lot by model: 0% to 73% on real images (Table 10, p20).
- **Saxena: PARTLY.** "some models exhibit bias toward a single “default” time" (p4). "Some", not "often". 10:10 appears in its sample outputs (p10).
- **New wording:** "…and some models often fall back to a default reading such as 10:10 (Saxena et al., 2025; Lin et al., 2025)."

### S07. "Fu et al. (2025) observe it in GPT-4.1 when the hands are drawn in an unusual style and suggest that the model relies too much on hand thickness."

- **Fu: CORRECT.** "with the modified hands clock dataset … the model confuses the functions of the clock hands" (p3); "overly rely on the thickness" (p4). Note: Fu also saw it, less often, with distorted dials (p4). The PDF is the arXiv version; the IEEE Internet Computing details could not be checked from it.

### S08. "Choi et al. (2026) count answers that would be correct with the hands swapped and slightly reduce such errors with preference training that uses swapped times as negatives, and Cazzaniga (2026) finds swapped hands even in generated clock images."

- **Choi, counting: CORRECT.** "a prediction is considered correct even if the hour and minute hands are swapped" (p6).
- **Choi, "slightly reduce": CORRECT from the table, but it is our reading.** Table 3 (p5), swap gap in full-time accuracy, before → after Swap-DPO: Gemma 2.9 → 2.6, Qwen 2.4 → 2.0, Llama 2.3 → 2.3 points. The authors themselves say it "substantially mitigates hour–minute hand confusion" (p8). A reviewer may notice.
- **Choi, "uses swapped times as negatives": PARTLY.** "If the SFT model produces a clearly incorrect prediction, we directly use it as yl" (p5). Swapped times are used only when the prediction was correct or near-correct.
- **Cazzaniga: CORRECT.** Swapped hands are "more frequent when the hands are described in words (8%) than with digits (5%)" (p9), text-to-image models.
- **New wording:** "Choi et al. (2026) count answers that would be correct with the hands swapped; after preference training whose negatives include swapped times, this gap shrinks only slightly in their results, and Cazzaniga (2026) finds…"

### S09. "Other work trains dedicated clock readers, which still misread clocks whose hands look alike (Yang et al., 2022), or fine-tunes VLMs for dial reading (Hu et al., 2026)."

- **Yang: TOO STRONG (mild).** One failure case: "the model reads swapped hands … the hands appear to be of similar length" (p8). It is not measured.
- **Hu: CORRECT.** "supervised fine-tuning" and reinforcement training of Qwen3-VL-4B on clocks and gauges (pp6–7).
- **New wording:** "…dedicated clock readers, which can still misread clocks whose hands look alike (Yang et al., 2022)…"

### S10. "All of this work uses images; none asks whether the confusion survives without visual input, or what inside the language model produces it."

- **Group: CORRECT** for the six papers cited in S06–S09, as far as the sections read go. Cazzaniga describes hands in words, but to an image generator (p2). Hu probes visual features (p1), not the language model's handling of hand roles.

### S05. "…a narrow band of layers is enough, and that the same block works in a text-only language model, linking clock reading to recent work on binding in language models (Feng and Steinhardt, 2024; Prakash et al., 2026; Gur-Arieh et al., 2026)."

- **Feng, Prakash, Gur-Arieh: CORRECT.** All three study how language models bind entities in context (p1 of each). The link itself is our claim.

### S11. "Feng and Steinhardt (2024) argue that models attach abstract binding IDs to entities and their attributes."

- **Feng: CORRECT.** "attaching binding ID vectors to corresponding entities and attributes" (p1).

### S12. "Later studies show that the order of mention is encoded and causally decides binding (Dai et al., 2024), that attention “lookbacks” use this information to fetch the bound value (Prakash et al., 2026), and that retrieval mixes positional, lexical and reflexive mechanisms (Gur-Arieh et al., 2026)."

- **Dai: CORRECT.** "proving the causality between OI and binding behaviour" (p1).
- **Prakash: CORRECT.** "the LM assigns ordering IDs (OIs; Dai et al. 2024)" (p2), retrieved by lookbacks.
- **Gur-Arieh: CORRECT.** "supplement the positional mechanism with a lexical mechanism … and a reflexive mechanism" (p1).

### S13. "Binding also underlies variable tracking in programs (Wu et al., 2025), and in arithmetic, attention moves operand information to the answer position before late layers compute the result (Stolfo et al., 2023; Mamidanna et al., 2025)."

- **Wu: PARTLY.** "training a Transformer to dereference queried variables in symbolic programs" (p1). This is a small model trained from scratch on synthetic programs, not language models in general.
- **Stolfo: CORRECT.** Information goes "to the final token using the attention mechanism", then MLP modules compute (p1).
- **Mamidanna: CORRECT.** "meaningful computation occurs very late … and only at the last token" (p1).
- **New wording:** "A Transformer trained on synthetic programs also learns to bind variables (Wu et al., 2025), and in arithmetic…"

### S14. "Order also shapes behaviour more broadly: reordering premises changes reasoning accuracy (Chen et al., 2024), and facts are addressed by their position in the context, with the first-mentioned one easiest to reach (Zhou, 2026)."

- **Chen: CORRECT.** "permuting the premise order can cause a performance drop of over 30%" (p1).
- **Zhou: CORRECT.** "the first-mentioned fact is the easiest to reach" (p1; lists of 4–8 facts, p7). "Order of mention" is Zhou's term and is more exact than "position", since "Transfer counts facts, not tokens" (p22).

### S15. "When binding fails, the correct value can often still be decoded from the hidden state (Ravulapalli et al., 2026), and errors can arise from attention that favours recent values (Karim et al., 2026)."

- **Ravulapalli: TOO STRONG.** "probe accuracy on wrong trials exceeds the present-set baseline of 1/K = 0.125 by +0.196"; "The median pAcc | wrong is 0.29" (p3). On the main test the probe is right on about a third of failures, not "often".
- **Karim: PARTLY.** The recency link is there: wrong candidate "often due to recency bias" (p1). But the paper does not show that attention favours recent values: "late attention layers restore correct bindings, while late MLPs corrupt them" (p6).
- **New wording:** "When binding fails, the correct value can still be decoded from the hidden state above chance (Ravulapalli et al., 2026), and the errors often follow a recency bias (Karim et al., 2026)."

### S16. "These studies retrieve one queried value from a text-only context."

- **Group: TOO STRONG.** It fits the binding papers (Feng, Dai, Prakash, Gur-Arieh, Wu, Zhou). It does not fit Stolfo and Mamidanna, which compute an arithmetic result, or Chen, which tests multi-step reasoning.
- **New wording:** "The binding studies among these retrieve one queried value from a text-only context."

### S17. "The closest study is Zhou (2026), who shows that language models address a fact by its order of mention, and that these addresses are shared across contexts in a late-middle window of layers."

- **Zhou: CORRECT.** "they are shared in late-middle layers" (p1). Scope: lists of stated facts, mainly Qwen, Gemma and Llama; Zhou also words the idea as a hypothesis (p2). Optional: "who reports evidence that, in lists of facts, …".

### S18. "But Zhou studies which single fact is retrieved…" and "Zhou also finds the first-mentioned fact easiest to reach, whereas our minute slot wrongly takes the second number…"

- **Zhou, single fact: CORRECT.** The test is whether the answer is "the content of the designated fact" (p3).
- **Zhou, first easiest: CORRECT.** "later addresses crowd together and the first is easiest to reach" (p2).

### S19. "In concurrent work, Huang et al. (2026) study two people who share a fact: when the fact is updated for one of them, the new value can spill over to the other, mostly when the updated person is mentioned first, and they trace this to a small set of attention heads."

- **Huang: CORRECT.** "99.1% occurring only when Amanda precedes Ivy. We trace this to < 0.9% of attention heads" (p1). The update is an activation swap or model edit, not a new sentence in the prompt.

### S20. "VLMs make binding errors when several objects share features (Campbell et al., 2024)."

- **Campbell: CORRECT.** Errors follow "the probability of interference given the specific distribution of features" (p2).

### S21. "Mechanistic work has found binding IDs that link image objects to their descriptions (Saravanan et al., 2025), position IDs handled by specific attention heads (Assouel et al., 2025), spatial IDs written onto object words in a narrow band of middle layers (Kang et al., 2026), and ordering signals from both the vision encoder and the language model (Cui et al., 2026)."

- **Saravanan: CORRECT.** "a distinct Binding ID to an object's image tokens and its textual references" (p1).
- **Assouel: CORRECT.** "ID retrieval heads retrieve the position ID" (p2).
- **Kang: WRONG (the layers).** The IDs are bound to object words "in early layers" (p1, Figure 1). The narrow middle band is where those word tokens change the answer: "alters spatial belief specifically within a narrow band of intermediate layers" (p3).
- **Cui: CORRECT.** Ordering information comes from the vision encoder, with a secondary language-model mechanism (pp1–2); spatial relations.
- **New wording:** "…spatial IDs written onto object words, which change the answer only in a narrow band of middle layers (Kang et al., 2026)…"

### S22. "Binding visual agents and patients to sentence roles also fails in ways that depend on word order (Abtahi and Maksud, 2026)."

- **Abtahi: CORRECT.** "language- and order-specific bottlenecks" (p2), mainly in smaller and older models; large models "can largely solve the benchmark".

### S23. "VLMs can also follow prior knowledge instead of the image, for example when counting (Vo et al., 2026)."

- **Vo: CORRECT.** VLMs "are strongly biased" in counting altered familiar objects (p1).

### S24. "A related line of work shows that VLMs often encode information they do not use: spatial information that reaches the answer only under some prompts and layers (Wang and Xu, 2026), and visual evidence that is present in most wrong answers (Veikherman et al., 2026)."

- **Wang & Xu: CORRECT.** "encode spatial information in their hidden states, yet often fail to use it" (p1).
- **Veikherman: TOO STRONG.** "we estimate that visual-utilization failures account for 84.4% of LLaVA errors and 70.0% of Qwen errors" (p1). It is a probe estimate for two models on colour, material and shape questions.
- **New wording:** "…and visual evidence that a probe estimates to be present in most wrong answers to attribute questions (Veikherman et al., 2026)."

### S25. "These studies concern binding visual objects or positions."

- **Group: TOO STRONG.** Vo (biased counting) and Veikherman (unused evidence) are not about binding.
- **New wording:** "These studies concern how VLMs use visual input."

### S26. "We rely on attention knockout (Geva et al., 2023), a close relative of causal tracing (Meng et al., 2022), and like Geva et al. we block attention over windows of consecutive layers."

- **Geva: CORRECT.** "for a window of k layers around the ℓ-th layer" (p4).
- **Meng: CORRECT.** "a causal intervention for identifying neuron activations that are decisive" (p1). "Close relative" is our description.

### S27. "Attention knockout has also been used to trace how image information reaches the answer in VLMs (Zhang et al., 2025)."

- **Zhang et al.: CORRECT.** "attention knockout … to trace the information flow" (p4); LLaVA-series models.

### S28. "Window knockout has recently been applied to the same VLM families we study (Dehghan Tarzjani et al., 2026)…"

- **Dehghan Tarzjani: CORRECT.** Attention knockout "in a window of layers" (p4) on Qwen2.5-VL, InternVL3 and Gemma-3 (pp1, 5).

### S29. "…and Kadir and Sonntag (2026) show that attention interventions in VLMs are only convincing against random controls matched to the same layers, which we include."

- **Kadir: PARTLY.** "steering claims need many matched random draws; necessity claims need controls that separate targeted from generic damage" (p3). Their advice is many draws, not only matched layers. Their controls are random sets of attention heads; ours are random tokens, so "which we include" suggests more than we did.
- **New wording:** "…and Kadir and Sonntag (2026) argue that attention interventions in VLMs need many random controls matched by layer; our controls block random tokens in the same layers (one draw per key, ten in a follow-up)."

### S30. "We test three open VLM families at two sizes each (Table 1; Bai et al., 2025; Zhu et al., 2025; Gemma Team, 2025)."

- **Bai, Zhu, Gemma Team: CORRECT.** Each report covers its two sizes (Bai p4; Zhu p4; Gemma p2).

### S31. "InternVL3 builds on Qwen2.5 language models (Zhu et al., 2025), and Qwen2.5-VL is initialised from Qwen2.5 (Bai et al., 2025), so two of the three families share a language-model lineage."

- **Zhu: CORRECT.** InternVL3-2B uses Qwen2.5-1.5B and 8B uses Qwen2.5-7B (p4). One other size (9B) uses InternLM3.
- **Bai: CORRECT.** "initialized with pre-trained weights from the Qwen2.5 LLM" (p3).

### S32. "To test whether the wrong minute comes from attention to the hour number, we block attention edges (Geva et al., 2023)."

- **Geva: CORRECT.** Critical edges are "those that, when blocked", change the prediction (p4).

### S33. "Following calls to pre-register NLP studies (van Miltenburg et al., 2021), we pre-registered the mechanism tests…"

- **van Miltenburg: CORRECT.** "how NLP researchers could preregister their work" (p1).

### S34. "…a Holm correction is applied (Holm, 1979)…"

- **Holm: CORRECT.** "A Simple Sequentially Rejective Multiple Test Procedure" (p1).

### S35. "In cell A the hour number is also the last number mentioned, and Karim et al. (2026) link other binding errors to a recency bias."

- **Karim: CORRECT.** "selects the wrong candidate (often due to recency bias)" (p1).

### S36. "Qwen2.5-VL-3B and InternVL3-2B build on the Qwen2.5-3B and Qwen2.5-1.5B language models (Bai et al., 2025; Zhu et al., 2025; Qwen Team, 2024)."

- **Bai: CORRECT.** The 3B VL model has a 36-layer language model of width 2048 (Table 1, p4), initialised from Qwen2.5 (p3). The report does not name "3B" as the base; the size follows from these figures and the Qwen report.
- **Zhu: CORRECT.** "InternVL3-2B … Qwen2.5-1.5B" (p4).
- **Qwen Team: CORRECT.** Lists 1.5B (28 layers) and 3B (36 layers) models (p3).

### S37. "Slot order therefore explains at most part of the error, while the answer format changes how often it appears; format restrictions are known to change model performance (Tam et al., 2024)."

- **Tam: CORRECT.** "a significant decline in LLMs' reasoning abilities under format restrictions" (p1). Text-only LLMs, as in our test.

### S38. "This gap between what is encoded and what is answered has also been reported for other VLM tasks (Zhang, 2026; Nooralahzadeh et al., 2026)."

- **Zhang 2026: CORRECT.** "mid layers encode the ground-truth answer in 68–91% of errors" (p1).
- **Nooralahzadeh: CORRECT.** Failing models "still encode the visual evidence as strongly" (p1).

### S39. "Like any attention knockout (Geva et al., 2023), our block removes only the direct path; hour information could still reach the minute slot indirectly…"

- **Geva: CORRECT.** "it is still possible that information passed across these positions in earlier layers" (p9).

### S40. "Later parts of a model can also partly compensate for ablated components (McGrath et al., 2023; Rushing and Nanda, 2024)…"

- **McGrath: CORRECT.** "ablations of one attention layer … cause another layer to compensate" (p1).
- **Rushing and Nanda: CORRECT.** "later components will change their behavior to compensate"; self-repair is "imperfect" (p1).

### S41. "The random controls in Tables 3 and 4 use one draw per key, which Kadir and Sonntag (2026) show can vary widely…"

- **Kadir: PARTLY.** The wide spread is for steering random head-sets: "single random draws range from −0.34 to +0.84" (p3). In their masking test, which is closer to our block, random controls stay near zero: "means lie within 0.003 of zero" (p8).
- **New wording:** "…use one draw per key; Kadir and Sonntag (2026) show that single random draws can vary widely in attention steering, so we ran ten further draws per key, which support them except for InternVL3-2B with all layers blocked (Appendix D)."
