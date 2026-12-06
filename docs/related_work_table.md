# Related-work table (post hoc listing of `refs/related_work.bib`)

Generated 2026-12-06 from `refs/related_work.bib` (48 entries; the bib was not changed). Titles are copied from the bib with the TeX braces removed. The bib has no DOIs, so the identifier column gives the arXiv ID. The group assignment (1 to 4) is my own, made for this table: group 1 is the brief's section 6 list of closest papers minus Geva et al. 2023.

**How to read the two status columns.** *Venue status* comes from each entry's `note` field: "confirmed" means the arXiv page's own Comments line names the venue (the proceedings page was not checked, for any entry); "unconfirmed" means the page does not show the venue that the automated report gave. *Read status* is taken from `refs/VERIFICATION_LOG.md` and the bib notes: for every paper only the arXiv abstract page was opened (title, authors, v1 date, Comments line). **No paper in the bib is recorded as read in full**, and the claims in the "Shows" comment lines of the bib were written from the abstract only. This table does not change that: I did not open any paper to make it. The brief (section 6) says the closest papers must be read in full before the related-work section is written.

Counts: 48 entries; 10 in group 1, 4 in group 2, 8 in group 3, 26 in group 4.

## 1. Closest prior work (the papers of the brief's section 6 table, except Geva et al. 2023, which is a method we use and is in group 2)

| # | Bib # | Bib key | Title | First author, year | arXiv ID | Venue as written in the bib | Venue status | Read |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | `choi2026tickTockVQA` | It's Time to Get It Right: Improving Analog Clock Reading and Clock-Hand Spatial Reasoning in Vision-Language Models | Choi 2026 | 2603.08011 | Accepted to CVPR 2026 Findings | confirmed (arXiv Comments line) | abstract page only |
| 2 | 3 | `ravulapalli2026legible` | Legible Failures: Detecting and Repairing In-Context Binding Errors | Ravulapalli 2026 | 2609.11216 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |
| 3 | 4 | `karim2026attentiondeficits` | Attention Deficits in Language Models: Causal Explanations for Procedural Hallucinations | Karim 2026 | 2602.19239 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |
| 4 | 5 | `wang2026knowing` | Knowing Isn't Always Saying: When Do Spatial Encodings Reach Answers in Vision-Language Models? | Wang 2026 | 2608.22916 | Accepted to appear in the EMNLP 2026 Main Conference | confirmed (arXiv Comments line) | abstract page only |
| 5 | 6 | `hong2026excise` | EXCISE: Locating and Excising Distracting Sentences in Medical Question Answering | Hong 2026 | 2610.35558 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |
| 6 | 7 | `qu2026fourstage` | A Four-Stage Decomposition of Word-Problem Solving and Mechanistic Fragility in LLM Math Reasoning | Qu 2026 | 2609.17804 | none in the bib | unconfirmed (report said Findings of EMNLP 2026) | abstract page only |
| 7 | 16 | `takagi2025multiattribute` | Interpreting Multi-Attribute Confounding through Numerical Attributes in Large Language Models | Takagi 2025 | 2511.04053 | Accepted to IJCNLP-AACL 2025 (Main) | confirmed (arXiv Comments line) | abstract page only |
| 8 | 8 | `fu2025haveMLLMs` | Have Multimodal Large Language Models (MLLMs) Really Learned to Tell the Time on Analog Clocks? | Fu 2025 | 2505.10862 | none in the bib | unconfirmed (report said IEEE Internet Computing (Jul/Aug 2025)) | abstract page only |
| 9 | 11 | `campbell2024binding` | Understanding the Limits of Vision Language Models Through the Lens of the Binding Problem | Campbell 2024 | 2411.00238 | none in the bib | unconfirmed (report said NeurIPS 2024) | abstract page only |
| 10 | 14 | `feng2024bind` | How do Language Models Bind Entities in Context? | Feng 2023 | 2310.17191 | none in the bib | unconfirmed (report said ICLR 2024) | abstract page only |

## 2. Method papers (methods we use or must defend: attention knockout, causal mediation, patching and random-control pitfalls)

| # | Bib # | Bib key | Title | First author, year | arXiv ID | Venue as written in the bib | Venue status | Read |
|---|---|---|---|---|---|---|---|---|
| 11 | 17 | `geva2023dissecting` | Dissecting Recall of Factual Associations in Auto-Regressive Language Models | Geva 2023 | 2304.14767 | Proceedings of EMNLP 2023 | confirmed (arXiv Comments line) | abstract page only |
| 12 | 24 | `stolfo2023mechanistic` | A Mechanistic Interpretation of Arithmetic Reasoning in Language Models using Causal Mediation Analysis | Stolfo 2023 | 2305.15054 | Proceedings of EMNLP 2023 | confirmed (arXiv Comments line) | abstract page only |
| 13 | 43 | `makelov2023illusion` | Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace Activation Patching | Makelov 2023 | 2311.17030 | NeurIPS 2023 Workshop on Attributing Model Behavior at Scale | confirmed (arXiv Comments line) | abstract page only |
| 14 | 42 | `kadir2026visualheads` | What Do Visual-Head Discovery Scores Actually Find? Attention Source, Necessity, and Random-Control Pitfalls in Vision-Language Models | Kadir 2026 | 2610.13111 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |

## 3. Clock and VLM benchmarks (clock reading, dial and gauge reading, measurement benchmarks, clock datasets)

| # | Bib # | Bib key | Title | First author, year | arXiv ID | Venue as written in the bib | Venue status | Read |
|---|---|---|---|---|---|---|---|---|
| 15 | 2 | `ticktockvqa_segmented_mirror` | TickTockVQA-segmented (Hugging Face dataset mirror) | n/a | none | https://huggingface.co/datasets/monica-sekoyan/TickTockVQA-segmented | n/a (web page / blog, not a paper) | dataset page opened; test split used in run R3 (not a paper) |
| 16 | 21 | `saxena2025lostintime` | Lost in Time: Clock and Calendar Understanding Challenges in Multimodal LLMs | Saxena 2025 | 2502.05092 | Accepted at the ICLR 2025 Workshop on Reasoning and Planning for Large Language Models | confirmed (arXiv Comments line) | abstract page only |
| 17 | 33 | `safar2025clockbench` | ClockBench | Safar 2025 | none | https://clockbench.ai | n/a (web page / blog, not a paper) | web page only (linked PDF could not be read) |
| 18 | 34 | `inoue_howais_substack` | How AIs Fail at Reading Clocks | Inoue 2026 | none | Substack blog post (URL not found) | n/a (web page / blog, not a paper) | not found; never read |
| 19 | 9 | `hu2026statebeyondappearance` | State Beyond Appearance: Diagnosing and Improving State Consistency in Dial-Based Measurement Reading | Hu 2026 | 2604.26614 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |
| 20 | 28 | `mueez2026gauge` | Vision-Language Models for Analog Gauge Reading: An Empirical Study of Specialization, Transfer and Reliability | Mueez 2026 | 2608.17723 | Submitted to Engineering Applications of Artificial Intelligence | not a venue yet: submitted to a journal | abstract page only |
| 21 | 29 | `lin2025measurebench` | Do Vision-Language Models Measure Up? Benchmarking Visual Measurement Reading with MeasureBench | Lin 2025 | 2510.26865 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |
| 22 | 35 | `cazzaniga2026always1010` | It's Always 10:10: Reference Images Break a Bias That Prompts Only Dent | Cazzaniga 2026 | 2610.11320 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |

## 4. Everything else (binding, arithmetic mechanisms, VLM interpretability, other)

| # | Bib # | Bib key | Title | First author, year | arXiv ID | Venue as written in the bib | Venue status | Read |
|---|---|---|---|---|---|---|---|---|
| 23 | 10 | `shkolnikov2026geometry` | Do Foundation Models Know Geometry? Probing Frozen Features for Continuous Physical Measurement | Shkolnikov 2026 | 2603.06459 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |
| 24 | 12 | `assouel2025visualsymbolic` | Visual Symbolic Mechanisms: Emergent Symbol Processing in Vision Language Models | Assouel 2025 | 2506.15871 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |
| 25 | 13 | `kang2026linearmechanisms` | Linear Mechanisms for Spatiotemporal Reasoning in Vision Language Models | Kang 2026 | 2601.12626 | none in the bib | unconfirmed (report said ICLR 2026) | abstract page only |
| 26 | 15 | `gurarieh2025mixing` | Mixing Mechanisms: How Language Models Retrieve Bound Entities In-Context | Gur-Arieh 2025 | 2510.06182 | Accepted to ICLR 2026 Main Conference | confirmed (arXiv Comments line) | abstract page only |
| 27 | 18 | `zhang2024arithmetic` | Interpreting and Improving Large Language Models in Arithmetic Calculation | Zhang 2024 | 2409.01659 | International Conference on Machine Learning (ICML) | confirmed (arXiv Comments line) | abstract page only |
| 28 | 19 | `sandoval2025evenheads` | Even Heads Fix Odd Errors: Mechanistic Discovery and Surgical Repair in Transformer Attention | Sandoval 2025 | 2508.19414 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |
| 29 | 20 | `wu2025variablebinding` | How Do Transformers Learn Variable Binding in Symbolic Programs? | Wu 2025 | 2505.20896 | International Conference on Machine Learning (ICML) | confirmed (arXiv Comments line) | abstract page only |
| 30 | 22 | `dai2024binding` | Representational Analysis of Binding in Language Models | Dai 2024 | 2409.05448 | none in the bib | unconfirmed (report said EMNLP 2024) | abstract page only |
| 31 | 23 | `saravanan2025incontextbinding` | Investigating Mechanisms for In-Context Vision Language Binding | Saravanan 2025 | 2505.22200 | Accepted to MIV at CVPRW 2025 (Oral) | confirmed (arXiv Comments line) | abstract page only |
| 32 | 25 | `nikankin2024arithmetic` | Arithmetic Without Algorithms: Language Models Solve Math With a Bag of Heuristics | Nikankin 2024 | 2410.21272 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |
| 33 | 26 | `mamidanna2025allforone` | All for One: LLMs Solve Mental Math at the Last Token With Information Transferred From Other Tokens | Mamidanna 2025 | 2509.09650 | EMNLP 2025 Main Conference | confirmed (arXiv Comments line) | abstract page only |
| 34 | 27 | `baeumel2025lookahead` | The Lookahead Limitation: Why Multi-Operand Addition is Hard for LLMs | Baeumel 2025 | 2502.19981 | "Pre-print" (arXiv Comments line) | unconfirmed (report said BlackboxNLP 2025) | abstract page only |
| 35 | 30 | `oh2026rebinding` | A retrieval conditioned rebinding circuit for dynamic entity tracking in large language models | Oh 2026 | 2606.08644 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |
| 36 | 31 | `dai2026cellbased` | Cell-Based Representation of Relational Binding in Language Models | Dai 2026 | 2604.19052 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |
| 37 | 32 | `nooralahzadeh2026arbitration` | Arbitration Failure, Not Perceptual Blindness: How Vision-Language Models Resolve Visual-Linguistic Conflicts | Nooralahzadeh 2026 | 2604.09364 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |
| 38 | 36 | `zhou2026ordinal` | The Geometry of Contextual Relations: Language Models Address Facts by Order of Mention | Zhou 2026 | 2610.00910 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |
| 39 | 37 | `prakash2025lookback` | Language Models use Lookbacks to Track Beliefs | Prakash 2025 | 2505.14685 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |
| 40 | 38 | `cui2026dualspatial` | The Dual Mechanisms of Spatial Variable Binding in Vision-Language Models | Cui 2026 | 2603.22278 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |
| 41 | 39 | `savietto2026geometry` | The Geometry of Representational Failures in Vision Language Models | Savietto 2026 | 2602.07025 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |
| 42 | 40 | `chen2024premiseorder` | Premise Order Matters in Reasoning with Large Language Models | Chen 2024 | 2402.08939 | Published at ICML 2024. Xinyun and Ryan contribute equally | confirmed (arXiv Comments line) | abstract page only |
| 43 | 41 | `dawlah2026bagofconcepts` | A Bag of Concepts? Testing Role-Filler Binding in the Verbalizable Workspace | Dawlah 2026 | 2611.19176 | Accepted at Interpretability as a Science Workshop, NeurIPS 2026 | confirmed (arXiv Comments line) | abstract page only |
| 44 | 44 | `abtahi2026rolecue` | ROLECUE: Diagnosing Cross-Lingual Role-Binding Failures in Vision-Language Models | Abtahi 2026 | 2611.10575 | Accepted to WACV 2027, Evaluations and Datasets Track | confirmed (arXiv Comments line) | abstract page only |
| 45 | 45 | `veikherman2026unused` | Encoded but Unused: Bounding the Sources of VLM Errors | Veikherman 2026 | 2610.29241 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |
| 46 | 46 | `zhang2026disconnected` | Encoded but Disconnected: Decomposing Vision-Language Model Failures under a Patching Null | Zhang 2026 | 2610.00024 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |
| 47 | 47 | `schaumloffel2026localization` | Mechanisms of Object Localization in Vision-Language Models | Schaumlöffel 2026 | 2605.19792 | Accepted at CVPR 2026 | confirmed (arXiv Comments line) | abstract page only |
| 48 | 48 | `tarzjani2026verdicts` | Where Verdicts Form and Hazards Get Lost: Causal Tracing of Safety in Vision-Language Models | Tarzjani 2026 | 2610.07514 | none in the bib | none (no venue on the arXiv page; preprint) | abstract page only |

## Counts by venue status

- confirmed: 16
- n/a: 3
- none: 21
- not a venue yet: submitted to a journal: 1
- unconfirmed: 7

Read in full: 0 of 48 (abstract page only: 45; dataset page: 1; web page only: 1; not found: 1).
