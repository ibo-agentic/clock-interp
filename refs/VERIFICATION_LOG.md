# Reference verification log

Source list: `docs/novelty_check_2026-11-14.md` (the report: table of 20 papers + the papers mentioned in its text). Checked 2026-11-15 by opening each arXiv abstract page (https://arxiv.org/abs/<id>) or the paper's own web page, comparing title words, first author, year and the venue the report gives. TickTockVQA was checked 2026-11-14.

**What was checked:** the page exists; title, authors, v1 date; the page's Comments / journal-reference line. **What was NOT checked:** the numerical findings and method descriptions quoted in the report (e.g. accuracies, "+16.7-22.8 points", "68-81%"), the contents of the papers beyond the abstract page, and venue claims that the arXiv page does not state (those are marked VENUE UNCONFIRMED in `related_work.bib`; the paper may well be published there, check the proceedings before citing the venue).

Result: all 31 arXiv ids (30 of the report + TickTockVQA) exist and match title, first author and date. The report's 33 sources also include ClockBench (page only) and the Inoue Substack post (not found).

## Discrepancies between the report and the sources (to fix before citing)
| paper | report says | source says |
|---|---|---|
| Wang & Xu, arXiv:2608.22916 | preprint | arXiv Comments: "Accepted to appear in the EMNLP 2026 Main Conference" |
| Takagi et al., arXiv:2511.04053 | preprint | arXiv Comments: "Accepted to IJCNLP-AACL 2025 (Main)" |
| Mueez et al., arXiv:2608.17723 | preprint | arXiv Comments: "Submitted to Engineering Applications of Artificial Intelligence" |
| Qu & Gomes, arXiv:2609.17804 | Findings of EMNLP 2026 | no acceptance note on the arXiv page (venue unconfirmed) |
| Fu et al., arXiv:2505.10862 | IEEE Internet Computing (Jul/Aug 2025) | arXiv page does not mention it (unconfirmed); arXiv authors: Tairan Fu, Miguel Gonzalez, Javier Conde, Elena Merino-Gomez, Pedro Reviriego |
| Baeumel et al., arXiv:2502.19981 | BlackboxNLP 2025 | arXiv Comments: "Pre-print" (unconfirmed) |
| Feng & Steinhardt, arXiv:2310.17191 | 2024 (ICLR 2024) | arXiv v1 26 Oct 2023 (v2 6 May 2024); ICLR not shown on the page |
| Campbell et al., arXiv:2411.00238 | NeurIPS 2024 | no venue on the arXiv page (unconfirmed) |
| Kang et al., arXiv:2601.12626 | ICLR 2026 | no venue on the arXiv page (unconfirmed) |
| Dai, Heinzerling, Inui | EMNLP 2024 (no arXiv id given) | arXiv:2409.05448 found by title; no venue on the page (unconfirmed); v2 withdrawn |
| Gur-Arieh et al., arXiv:2510.06182 | 2026 | arXiv v1 7 Oct 2025; venue confirmed "Accepted to ICLR 2026 Main Conference" |
| EXCISE, arXiv:2610.35558 | (described as a general attention-knockout method) | the title is "EXCISE: Locating and Excising Distracting Sentences in Medical Question Answering"; method details and numbers unchecked |
| Hu et al., arXiv:2604.26614 | "State Beyond Appearance (TriSCA)" | TriSCA is the method name in the abstract; the full title is "State Beyond Appearance: Diagnosing and Improving State Consistency in Dial-Based Measurement Reading" |
| ClockBench (clockbench.ai) | technical report, humans 89.1% vs best model 13.3% at launch | the page exists (author Alek Safar, no date shown), the linked PDF could not be read, no arXiv paper found; the launch figures are not on the current page (which shows a later leaderboard) |
| Inoue, Substack "How AIs Fail at Reading Clocks" | blog post | could not be located (no URL); kept in the bib as UNVERIFIED, not citable as peer work |
| Geva et al. 2023; Stolfo et al. 2023 | EMNLP 2023 (no ids given) | arXiv:2304.14767 and arXiv:2305.15054 found by title; EMNLP 2023 confirmed by the Comments lines |

## Entries in `related_work.bib` (34 = 31 arXiv papers + the TickTockVQA dataset mirror + ClockBench + the Inoue blog post)
Verified with venue confirmed on the page: Choi (CVPR 2026 Findings), Wang & Xu (EMNLP 2026 Main), Gur-Arieh (ICLR 2026 Main), Takagi (IJCNLP-AACL 2025 Main), Geva 2023 (EMNLP 2023), Zhang (ICML 2024), Wu (ICML 2025), Saxena (ICLR 2025 workshop), Saravanan (CVPRW 2025), Stolfo (EMNLP 2023), Mamidanna (EMNLP 2025 Main).
Verified, venue unconfirmed (7): Qu & Gomes, Fu, Campbell, Kang, Feng & Steinhardt, Dai 2024, Baeumel. Verified, submitted to a journal per the page: Mueez.
Verified preprints (no venue on the page): Legible Failures, Attention Deficits, EXCISE, TriSCA paper (Hu), Shkolnikov, Assouel, Sandoval, Nikankin, MeasureBench, Oh & Demberg, Dai 2026, Nooralahzadeh.
Partly verified / unverified: ClockBench (page only), Inoue Substack (not found).

## To do before submission
- Check the proceedings page of every VENUE UNCONFIRMED entry (or cite as arXiv).
- Read the four closest papers (Legible Failures, Attention Deficits, EXCISE, Wang & Xu) beyond the abstract: this log does not verify what the report says about their methods and numbers.
- Re-check ARR's three-month contemporaneity rule against the actual submission date (EXCISE is dated 26 Oct 2026).
- Search again in late December 2026 (the report's own advice).
