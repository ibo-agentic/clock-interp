# Clock Interp

> **Note (2026-11-28):** the numbers in this README come from the early phase (Steps 1-3, Qwen2.5-VL-3B/7B) and were produced with the
> Qwen checkpoints' default repetition penalty 1.05. They are superseded by `FINDINGS.md` (headline decoding: greedy, repetition
> penalty 1.0, six models; e.g. "wrong despite both hands right" is 70.5% of 122 clocks there, not 66% of 147). Current status and a
> sourced fact sheet: `FINDINGS.md` and `docs/HANDOVER_FACTS.md`.

Mechanistic interpretability project on why vision-language models (VLMs)
misread analog clocks, especially swapping the hour and minute hands.

- **Step 1: behavior check.** Generate synthetic clocks, ask a VLM to read
  them, analyze the errors. Found: Qwen2.5-VL-3B-Instruct reads clocks badly
  (~2% exact accuracy), but often *describes* the hands correctly in words.
- **Step 2: probing.** Is the true hand angle linearly decodable from the
  model's hidden states, even on images where its final answer is wrong? If
  so, the information was there -- the model just failed to use it.
- **Step 3: causal intervention.** Probing only shows the angle is present;
  it can't show the model actually *uses* it. This step tests that causally:
  patch one clock's hidden states into another's forward pass and see if the
  stated minute moves, and steer along the probe's own weight direction and
  see if that moves it. Found: the stated minute IS causally read out of
  image-token positions in a mid-depth window (not the final token) -- but a
  specific cross-model claim about WHERE in that window (Qwen2.5-VL-7B vs.
  3B) did NOT survive an independent replication on fresh pairs. See
  "Causal intervention" below for what replicated and what didn't.

## Results

### Behavior

- **Exact accuracy is 1.8-2.2%** -- 1.8% with the plain "what time is it"
  prompt (`results/results.csv`, n=500), 2.2% with a "describe the hands,
  then answer" prompt (`results/describe.csv`, n=500). Reproduce:
  ```
  python clocks.py --n 500 --seed 42 --out_dir data
  python eval_behavior.py --data_csv data/data.csv --images_dir data --out_csv results/results.csv
  python analyze.py --results_csv results/results.csv --images_dir data --out_dir analysis_output
  ```
- **The model describes the minute hand's position correctly 82% of the
  time** (`results/describe_positions.csv`, n=480, `minute_desc_ok` column,
  allowing +/-1 clock-number tolerance since the hand often sits between two
  numbers). Reproduce:
  ```
  python balanced_clocks.py   # writes data_positions/ (480 clocks, 12 exact minute positions x 40)
  python describe_check.py --data_csv data_positions/data.csv --images_dir data_positions \
      --out_csv results/describe_positions.csv
  ```
- **Even when it describes BOTH hands correctly, it still answers wrong 66%
  of the time** (147/480 images had both `minute_desc_ok` and `hour_desc_ok`
  true; of those, 66.0% still had the wrong final HH:MM). This is the core
  behavioral finding: perceiving the hands correctly and composing the right
  answer are two separate steps, and the second one is failing far more
  often than the first.

  > **Historical (early phase, 2026-09-21; Qwen2.5-VL-3B, `repetition_penalty` 1.05).** Current value (penalty 1.0, `docs/paper_numbers.md`): 70.5% of 122 clocks.
- **The "hand at number N -> minutes" conversion works for familiar
  positions and fails completely for others.** Grouping `describe_positions.csv`
  by the number the model *said* the minute hand was at (`said_minute_number`)
  and checking whether the final answer's minute matches that number's
  target (`N * 5`, or `0` for `N=12`):

  | said N | 12 | 9 | 6 | 10 | 3 | 4 | 2 | 5 | 7 |
  |---|---|---|---|---|---|---|---|---|---|
  | n | 120 | 22 | 125 | 33 | 57 | 43 | 50 | 27 | 3 |
  | conversion correct | 100% | 100% | 89% | 45% | 61% | 47% | **0%** | **0%** | 0% |

  The clock-face landmarks (12, 9, 6) convert essentially perfectly; several
  others (2, 5, and the n=3 case of 7) convert at 0%. Reproduced from the same
  `describe_positions.csv` above, grouped with pandas (`groupby("said_minute_number")`).

  > **Historical (early phase, 2026-09-21; Qwen2.5-VL-3B, `repetition_penalty` 1.05).** The table above is kept as first reported; `docs/paper_numbers.md` has no recomputation of this grouping at penalty 1.0.
- **In text only (no image, hand positions given in words), the same
  conversions are 100% correct.** Reproduce: `python text_only_check.py`
  (prints to the console; a small hand-checked qualitative probe -- 8
  full "minute-hand at X, hour-hand at Y" cases plus 7 pure "number N ->
  minutes" cases -- not a large-sample CSV like the others above). Together
  with the previous point, this localizes the failure: the model *can* both
  perceive the hand position and do the number arithmetic in isolation; it
  fails at using the two together when reading an actual image.

  > **Historical (early phase, 2026-09-21; Qwen2.5-VL-3B, `repetition_penalty` 1.05).** "100% correct" came from a small hand-checked probe. The later 432-key text-only test (penalty 1.0, `docs/paper_numbers.md`) gives Qwen2.5-VL-3B 64.4% minute accuracy, so the "localizes the failure" reading above is superseded.

### Probing

Is the true minute-hand angle linearly decodable from the model's LLM hidden
states on the clock image -- including on images the model itself answered
wrong? Using the last-token hidden state at every layer of the 36-layer LLM
stack (`hidden_last` in `probe_output/probe_results/per_layer_results.csv`,
`split="all"`, n=480 balanced clocks):

- **Layer 0 (the embedding layer) is at chance**: R² ~ 0 (-0.002), 12-way
  classification accuracy 4.4% (chance is 1/12 = 8.3%).
- **R² rises to 0.86 by layer 1**, peaks around **R² = 0.94 at layer 21**,
  and is still **R² = 0.88 at the final layer (36)** -- the signal survives
  to the very output of the network, not just in early/middle layers.
- **Mean angular error is 8-12 degrees** across the layers where the angle
  is decodable (out of a 360-degree circle -- for reference, each clock
  number is 30 degrees apart).
- **12-way nearest-clock-number classification reaches ~95%** at the best
  layers.
- **Controls hold**: the shuffled-label baseline (same probe, labels
  randomly permuted) stays negative at every layer (R² between -0.005 and
  -0.28), confirming the probe is picking up a real, consistent signal in
  the activations rather than overfitting noise.
- The `vision_encoder` representation (probed directly on the vision
  tower's raw forward output, before it reaches the LLM at all) scores even
  higher, **R² = 0.96** (`probe_output/probe_results/summary_table.csv`).

  > **Caveat found while building Step 3's `--verify`:** in this
  > transformers version, the tensor that actually reaches the LLM's
  > `inputs_embeds` is `get_image_features(...).pooler_output`, produced by
  > an extra step *downstream* of the vision tower's own forward output --
  > confirmed by patching each and checking whether the LLM's hidden states
  > actually change (they didn't, for the raw output; they do, for
  > `pooler_output` -- see `intervene.py`'s module docstring and
  > `verify_vision_swap`). Step 2's extraction (`probe.py`) was never
  > updated to capture `pooler_output` specifically, so treat "R² = 0.96"
  > above as a property of the vision tower's raw representation, not
  > necessarily the exact tensor the LLM consumes -- they may differ. This
  > doesn't affect the `hidden_last`/`hidden_meanpool` numbers above (those
  > come from the LLM's own layers, downstream of wherever the merge
  > happens either way), only the `vision_encoder` row's exact
  > interpretation.

Reproduce:
```
python clocks.py --balanced --out_dir data_balanced --images_per_minute 8   # 480 clocks, all 60 minute values
python probe.py --stage extract --data_csv data_balanced/data.csv --images_dir data_balanced
python probe.py --stage probe
```
Full per-layer numbers: `probe_output/probe_results/per_layer_results.csv`
(filter `representation=="hidden_last"`, `hand=="minute"`, `split=="all"`).
Plots: `probe_output/probe_results/layers_minute.png`.

> **Note on `probe_output/probe_results/summary_table.csv`:** its `r2_correct`
> column for the minute-hand probe shows absurd values (e.g. `-6.3e+30`).
> This is a known numerical artifact of computing R² on the "answered
> correctly" subset when it has only 12 images (minute accuracy is ~2%, so
> there's almost nothing in that group) -- not a bug in the underlying
> signal. It's also a symptom of the float16/NaN issue `probe.py` has since
> been hardened against (float32 activations, per-layer NaN/Inf diagnostics,
> `--recover`); this particular run predates that fix. The `r2_all` and
> `r2_wrong` columns, and every number quoted above, are unaffected and were
> independently re-verified from `per_layer_results.csv` directly.

### Causal intervention (Step 3)

**Replicated: the stated minute is causally read out of image-token
positions in a mid-relative-depth window, not the final token, and not
because probing said so -- because activation patching moves the answer.**
On Qwen2.5-VL-3B's completed n=60 run (see `intervene.py`'s module
docstring for the full per-layer breakdown), patching clock B's hidden
states into A's image-token positions makes A's stated minute become B's
own stated minute up to 100% of the time at some layers; patching the
final-token position transfers it 0% of the time at every layer. This
within-model finding held up in the independent replication below, run on
completely fresh, non-overlapping pairs for BOTH models:

| | Qwen2.5-VL-3B | Qwen2.5-VL-7B | noise controls |
|---|---|---|---|
| image-token to_B transfer, relative depth 0.60-0.73 | 76% | 72% | 5-25% |

- The dependence on B's specific content (vs. matched-norm noise) falls off
  in the *same relative depth region* in both models.
- The vision-encoder ceiling condition (replacing the whole visual
  representation) transfers the minute 100% of the time in both models.

**NOT replicated: "7B keeps the minute in image tokens longer than 3B."** A
first look at the data suggested 7B holds onto it later (higher relative
depth) than 3B: at relative depth 0.60-0.73, 3B transferred 63% (n=36 pairs)
vs. 7B's 83% (n=40 pairs), pair-level permutation p=0.0137. That depth
window, however, was chosen *after* looking at the data it was then tested
on -- so it was re-run as an actual replication: fresh, non-overlapping
pairs for both models (`--exclude_pairs_from`, guaranteeing zero pair reuse
-- a different `--seed` alone does not, since pair selection is a
deterministic, seed-extending sequence), same window (0.60-0.73) fixed
*before* looking at the new data, analyzed with `analyze_replication.py`:

| | Qwen2.5-VL-3B | Qwen2.5-VL-7B |
|---|---|---|
| image-token to_B transfer, relative depth 0.60-0.73 (fresh pairs) | 75.6% (n=55) | 72.0% (n=93) |

Difference (3B - 7B): **+3.6%**, 95% bootstrap CI **[-7.9%, +15.0%]**,
two-sided permutation **p = 0.5433**. The CI comfortably straddles zero and
the sign even flipped from the original look (3B numerically *higher* this
time, not lower). **This is recorded as a failed replication, not a weak
trend** -- the most likely explanation is that the original window was
selected by looking at where 3B and 7B happened to differ in the same data
later used to test that difference, which is exactly the scenario a fixed,
pre-registered window is meant to rule out. The underlying WITHIN-model
finding above (image tokens, mid-depth window, near-zero at the final
token) is unaffected -- what didn't hold up is specifically the
*cross-model* claim about relative ordering within that window.

Reproduce the replication:
```
python intervene.py --experiment a --model_id Qwen/Qwen2.5-VL-3B-Instruct \
    --exclude_pairs_from intervene_output/qwen2.5-vl-3b/experiment_a_trials.csv \
    --n_pairs 100 --seed 1 --out_dir intervene_output_replication
python intervene.py --experiment a --model_id Qwen/Qwen2.5-VL-7B-Instruct \
    --exclude_pairs_from intervene_output/qwen2.5-vl-7b/experiment_a_trials.csv \
    --n_pairs 100 --seed 1 --out_dir intervene_output_replication
python analyze_replication.py \
    --model_a_name qwen2.5-vl-3b --model_a_csv intervene_output_replication/qwen2.5-vl-3b/experiment_a_trials.csv \
    --model_b_name qwen2.5-vl-7b --model_b_csv intervene_output_replication/qwen2.5-vl-7b/experiment_a_trials.csv \
    --rel_depth_min 0.60 --rel_depth_max 0.73
```
See "Multi-model replication" below for `--exclude_pairs_from`/`--seed`
determinism details, and the `intervene.py`/`compare_models.py` sections
for the full single-model per-layer results this summarizes.

### Conclusion

**The visual information about the minute hand's true angle survives to the
model's output layer and is not used.** A simple linear probe recovers it
with R² > 0.85 at almost every layer, including on images where the model's
own final answer got that hand wrong -- so this isn't a perception failure
("the model can't see the hands"). Combined with the behavior-check findings
above, the failure looks localized to the step that converts a correctly
perceived hand position into the correct number of minutes, especially for
clock positions other than the handful of familiar landmarks (12, 9, 6).

> **Historical (early phase, 2026-09-21; Qwen2.5-VL-3B, `repetition_penalty` 1.05).** "Is not used" is the early reading: a linear probe shows the angle is decodable, not whether the model uses it. For the current results see `FINDINGS.md` and `docs/paper_numbers.md`.

## Files

| File | Purpose |
|---|---|
| `clocks.py` | Draws synthetic analog clock PNGs + a metadata CSV of ground-truth times |
| `eval_behavior.py` | Loads Qwen2.5-VL-3B-Instruct and asks it to read each clock |
| `analyze.py` | Computes accuracy metrics, hand-swap rate, and saves example error images |
| `probe.py` | Step 2: extracts hidden states, probes them for the hand angles, and (via `--stage direction`) fits+saves a steering direction for Step 3 |
| `intervene.py` | Step 3: causal interventions -- activation patching between clocks (Experiment A) and steering along the probe direction at image-token positions (Experiment B) |
| `balanced_clocks.py` | Generates `data_positions/`: 480 clocks at exactly the 12 clock-number minute positions (40 each), for the position-accuracy breakdown |
| `describe_check.py` | "Describe the hands, then answer" prompt -- logs whether each hand was *described* correctly, separately from whether the final answer was correct |
| `eval_prompt2.py` | `eval_behavior.py` with the describe-then-answer prompt, for quick spot checks (small sample) |
| `text_only_check.py` | No-image sanity check: can the model do the "hand at number N -> minutes" conversion from a text description alone? |
| `clock_behavior.ipynb` | Step 1, bundled into one notebook, for Kaggle |
| `adapters.py` | One class per model family (Qwen2.5-VL, Gemma 3, InternVL3), behind a shared interface, so every script above can run against any of them -- see "Multi-model replication" below |
| `run_model.sh` | Runs the full pipeline (behavior check -> describe check -> text-only check -> probe -> `--verify` -> Experiment A) for ONE model, in order |
| `compare_models.py` | Builds one cross-model comparison table + a readout-curve-vs-relative-depth figure from multiple models' results |
| `analyze_replication.py` | Pair-level statistical comparison (permutation test + bootstrap CIs) of Experiment A's readout-window transfer rate between models, for replicating a finding on fresh pairs -- see `intervene.py`'s `--exclude_pairs_from` |
| `heads.py` | Step 4: head-level causal patching -- which individual attention heads (not just which layer) carry the minute from image tokens to the answer, and how that differs between models |
| `requirements.txt` | Python dependencies |

Directories produced by the scripts (gitignored where regenerable -- see
`.gitignore`; the Results section above says which script writes what).
Since multi-model support (see "Multi-model replication" below), every
script partitions its output by `<model_short_name>/` beneath ITS OWN
base directory (unchanged base names -- `results/`, `probe_output/`,
`intervene_output/` -- just one level deeper than before):

```
data/                    # clock_0000.png ... clock_0499.png + data.csv (Step 1, gitignored)
data_balanced/            # 480 clocks, equal count per minute value + data.csv (Step 2/3 input, gitignored)
data_positions/            # 480 clocks, 12 exact minute positions x 40 + data.csv (position-breakdown input, gitignored)
results/
  <original Qwen-3B files>  # results.csv, describe.csv, describe_positions.csv, prompt2.csv,
                          # describe20.csv, parse_failures.csv (from before multi-model support -- checked in)
  <model_short_name>/     # results.csv, parse_failures.csv (eval_behavior.py); describe.csv
                          # (describe_check.py); text_only.csv (text_only_check.py) -- one subfolder per model
analysis_output/         # summary.txt, by_hour.csv, by_minute_bucket.csv, examples/*.png (Step 1 -- not currently
                          # present in this repo snapshot; regenerate via analyze.py, small enough to check in)
probe_output/
  activations/            # hidden_last.npy, hidden_meanpool.npy, vision_meanpool.npy, index.csv (gitignored, ~150MB+)
  probe_results/
    <original Qwen-3B files>  # per_layer_results.csv, summary_table.csv, etc. (from before multi-model support)
    <model_short_name>/   # the same files, per model -- summary_table.csv, per_layer_results.csv,
                          # shuffled_label_control.csv, summary.txt, layers_minute.png, layers_hour.png,
                          # and (after `--stage direction`) one probe_direction_<representation>_<hand>_layer<N>.npz
                          # per fitted layer
intervene_output/
  <model_short_name>/     # experiment_a_trials.csv, experiment_a_summary.csv/.txt, experiment_a_layers.png,
                          # experiment_a_transfer_summary.csv, experiment_a_trials_with_transfer.csv,
                          # experiment_a_per_layer_transfer.csv, experiment_b_trials.csv,
                          # experiment_b_summary.csv/.txt, experiment_b_steering.png
outputs/compare/         # compare_models.py: comparison_table.csv/.txt, readout_curves.png
heads_output/
  <model_short_name>/     # heads_trials.csv, heads_summary.csv, heads_heatmap.png,
                          # heads_verification_report.txt/.csv (from --verify)
```

## Option A: Run on Kaggle (recommended)

1. Create a new Kaggle notebook and upload `clock_behavior.ipynb` (or copy/paste
   its cells).
2. In the notebook settings, turn on **GPU T4 x2** (or any T4) as the accelerator.
3. Run all cells top to bottom. The notebook:
   - installs the extra packages it needs (`transformers`, `accelerate`, `qwen-vl-utils`),
   - writes out `clocks.py` / `eval_behavior.py` / `analyze.py` into the Kaggle
     working directory (so it's fully self-contained -- you don't need to
     upload the repo separately),
   - generates 500 clocks, evaluates them, and analyzes the results.
4. The first run downloads the ~3B parameter model from Hugging Face (a few GB),
   which takes a few minutes. Generation for 500 images on a T4 in float16 takes
   roughly tens of minutes -- there's a commented-out line in the notebook to
   first run on a handful of images (`max_images=8`) to sanity-check everything
   works before committing to the full run.

`clock_behavior.ipynb` only covers Step 1. Step 2 (`probe.py`) isn't bundled
into a notebook yet -- on Kaggle, either upload it alongside `clocks.py` and
`eval_behavior.py` as plain files, or paste its contents into a `%%writefile
probe.py` cell the same way the Step 1 notebook does, then run it with
`!python probe.py --stage extract` / `--stage probe` in separate cells (so
the slow GPU stage and the fast CPU stage can be re-run independently).

## Option B: Run locally as scripts

```bash
pip install -r requirements.txt

# 1. Generate 500 clocks with random times, default style
python clocks.py --n 500 --out_dir data --seed 42

# 2. Ask the VLM to read every clock (needs a GPU with a few GB free)
python eval_behavior.py --data_csv data/data.csv --images_dir data --out_csv results/results.csv

# 3. Analyze the results
python analyze.py --results_csv results/results.csv --images_dir data --out_dir analysis_output

# 4. Step 2: generate the balanced probing dataset (480 clocks, 8 per minute value)
python clocks.py --balanced --out_dir data_balanced

# 5. Step 2: extract hidden states (needs a GPU) then probe them (CPU, fast)
python probe.py --stage extract   # slow: loads the model, runs all 480 images
python probe.py --stage probe     # fast: fits/cross-validates the probes, makes plots

# 6. Step 3: fit + save one steering direction per layer for Experiment B's
#    image-token steering sweep (needs --stage probe's output)
python probe.py --stage direction --direction_representation hidden_meanpool \
    --direction_hand minute --direction_layers 14,16,18,20,21,22,24

# 7. Step 3: verify the intervention mechanism actually works, BEFORE trusting a null result
python intervene.py --verify --experiment none

# 8. Step 3: causal interventions (needs a GPU) -- smoke-test first, then the full sweep
python intervene.py --max_pairs 1 --layers 0,1,21,36   # quick correctness check, a few minutes
python intervene.py --verify                            # full sweep, both experiments, verified
```

Each script also has a `--help` for its full option list, and each exposes a
plain Python function (`generate_dataset`, `run_eval`, `run_analysis`,
`extract_activations`, `run_probing`, `fit_probe_direction`,
`run_experiment_a`, `run_experiment_b`, `run_verification`) so you can call
it directly from a notebook or another script instead of the CLI.

## What each script does

### `clocks.py`

`generate_clock_image(hour, minute, save_path, ...)` draws one clock face with
matplotlib and saves it as a PNG. Controls: `hour_hand_length`,
`minute_hand_length`, `hour_hand_thickness`, `minute_hand_thickness`,
`show_numbers`, `show_ticks`. Default style: white face, black hands, hour
hand shorter *and* thicker than the minute hand (a fairly standard analog
clock look).

`generate_dataset(n, out_dir, seed, ...)` calls that in a loop with random
hour (1-12) and minute (0-59) values, and writes `data.csv` with one row per
image logging the true time and every rendering setting used, so the dataset
is fully reproducible from the CSV alone. This is the Step 1 dataset.

`generate_balanced_dataset(images_per_minute, out_dir, seed, ...)` (CLI:
`--balanced`) instead loops over every minute value 0-59 and draws
`images_per_minute` clocks at each (default 8, for 480 images total), each
with a random hour. This is the Step 2 probing dataset: a regression probe
over the full 0-360 degree angle needs even coverage of that range, which a
plain random draw doesn't guarantee at a few hundred samples.

### `eval_behavior.py`

Loads `Qwen/Qwen2.5-VL-3B-Instruct` via `transformers` in `float16` with
`device_map="auto"`. For each clock image it sends the prompt:

> "What time does this clock show? Answer only in HH:MM format."

and parses the reply with a regex for `H:MM` / `HH:MM`. If no such pattern is
found (or the numbers are out of a sane clock range), the row is marked
`parse_success=False` and also written to `parse_failures.csv` for quick
inspection -- these are logged, not silently dropped, since a parse failure is
itself a data point about model behavior. The model's full raw reply is
always saved in the `raw_answer` column of `results.csv`, alongside the
parsed prediction, so you can re-inspect or re-parse it later.

Generation is deterministic: greedy decoding (`do_sample=False`) with a small
`max_new_tokens` (16, since the expected answer is just `HH:MM`), plus a
fixed seed (`set_seed`, default 0) for full reproducibility.

### `analyze.py`

Reads `results.csv` and reports:

- **Exact accuracy** -- both hour and minute correct.
- **Hour accuracy / minute accuracy** -- each checked independently (so you
  can see e.g. "hour is almost always right but minute is often wrong").
- **Hand-swap rate** -- see below. Reported two ways: `hand_swap_rate_including_overlap`
  (over every parsed clock) and `hand_swap_rate_excluding_overlap` (over only
  the clocks where the hands are clearly apart -- see "overlap" below).
- **Accuracy within +/-5 minutes** -- using circular distance on a 12-hour
  face (so 11:58 vs. 12:02 counts as 4 minutes apart, not ~718).
- **Breakdown by hour** and **by minute bucket** (5-minute buckets, so you can
  compare "near :00" -- where both hands are close together -- against other
  times) -- see `by_hour.csv` / `by_minute_bucket.csv`.
- **Example images** for each error category, saved as PNG montages under
  `analysis_output/examples/` (`correct`, `hand_swap`, `hour_only_correct`,
  `minute_only_correct`, `within_5min`, `other_error`, `parse_failure`).

**Hand-swap heuristic:** on an analog face, the hour hand's position lines up
with a minute tick (hour `H` sits at the same angle as minute `H*5`), and the
minute hand's position lines up with an hour number (minute `M` sits at the
same angle as hour `round(M/5)`). We flag an answer as a "hand swap" if it
matches the time you'd get by reading the hands backwards this way. This is
an approximation (documented in `analyze.py::is_hand_swap`), not a ground
truth -- for times near quarter-hours a swapped reading can occasionally
coincide with another error type -- but it gives a useful rate to track.

**Overlap flag:** near times like 12:00, 1:05, or 2:11, the hour and minute
hands point close enough together that a swapped reading and a correct
reading look almost identical on the image -- so a "hand swap" there is much
less meaningful than one where the hands are clearly apart. `analyze.py`
flags any clock where the true hour and minute hands are within 15 degrees
of each other (`hands_overlap`, using the exact same angle formulas as the
renderer in `clocks.py::hand_angles`) as `is_overlap`, and the summary
reports `n_overlap_clocks` / `overlap_rate` plus the hand-swap rate computed
both with and without those clocks. The threshold is configurable via
`--overlap_threshold_deg`.

### `probe.py` (Step 2)

Two independent stages, selectable with `--stage extract` / `--stage probe` /
`--stage all` (default):

**`extract`** (needs a GPU) -- loads Qwen2.5-VL-3B-Instruct, runs every clock
image in `data_balanced/` through it once, and for each image saves:
  - the **last-token hidden state** at every LLM layer (`output_hidden_states=True`)
    -- the position the model uses to start generating its answer;
  - the same, **mean-pooled over the image-token positions** instead of the
    last token;
  - the **vision encoder's own output**, mean-pooled over its patch tokens
    (captured with a forward hook on the vision tower, located by scanning
    the model's module tree for a vision-transformer-looking class rather
    than a hardcoded attribute path, since that path has moved between
    transformers versions);
  - the model's generated answer (so we know, per image, whether each hand
    was read correctly).

Saved as `hidden_last.npy` / `hidden_meanpool.npy` / `vision_meanpool.npy`
(shape `(N, layers, hidden_dim)`, float32) plus `index.csv` (true time, true
hand angles, the model's answer, correctness flags). Memory stays low because
only one image's GPU activations exist at a time; the small float32 vectors
that get kept in RAM across all 480 images total roughly 300MB. Activations
are saved as float32 (not float16) because some hidden-state dimensions can
occasionally exceed float16's ~65504 max magnitude and silently become
inf/NaN -- `run_probing` also diagnoses, repairs, or skips any layer that
still has non-finite values (see `--recover` for repairing already-saved
files in place without re-extracting).

**`probe`** (CPU only, fast, re-runnable) -- loads the saved activations and,
for the minute-hand and hour-hand angle separately:
  - a **regression probe** (Ridge, after `StandardScaler` + `PCA`) predicting
    `sin`/`cos` of the true angle (so the probe never has to handle the
    359->0 degree wraparound directly), reported as R² and mean angular
    error in degrees;
  - a **classification probe** (multinomial logistic regression) predicting
    which of the 12 face numbers the hand is nearest to;
  - both cross-validated (5-fold by default) and run at **every layer**, for
    all three saved representations.

**Key analysis:** `cross_val_predict` gives one out-of-fold prediction per
image per layer. We then split those same predictions by whether *that
specific hand* was read correctly in the model's final answer (minute-hand
probe split by `minute_correct`, hour-hand probe split by `hour_correct` --
not by exact HH:MM match, which happens on only ~2% of images and would
leave the "correct" group too small to say anything) and compute R²/accuracy
separately for each group. If the angle is still decodable on the "wrong"
images, that demonstrates the information was present in the model's
activations even though it didn't make it into the answer.

**Controls:**
  - a **shuffled-label baseline** -- the identical probe pipeline, but with
    the true angle/label randomly permuted across images first, run at every
    layer. A real probe should clearly beat this; if it doesn't, it's fitting
    noise, not signal.
  - the **majority-class baseline** for classification (accuracy of always
    guessing the most common of the 12 positions).
  - for regression there's no separate "predict the mean" model to run: R² is
    defined so that always predicting the mean scores exactly 0, so R² is
    already its own baseline (R² < 0 means worse than that).
  - we deliberately skip probing a randomly-initialized model (it would
    roughly double the GPU extraction cost for a check the shuffled-label
    control already covers: whether the probe is finding real structure in
    *these* activations, vs. fitting noise).

Output: `probe_output/probe_results/per_layer_results.csv` (every layer x
hand x split x representation), `shuffled_label_control.csv`,
`summary.txt` / `summary_table.csv` (the best layer per representation x
hand, correct vs. wrong vs. shuffled, side by side), and `layers_minute.png`
/ `layers_hour.png` (R² and accuracy vs. layer, all/correct/wrong lines plus
the shuffled-label reference line).

**`--stage direction`** (CPU only) refits the minute-hand probe on ALL
images (no CV split -- for steering we want the single best-fit probe, not
a held-out estimate) at one layer (auto-picked as the best from
`per_layer_results.csv`, or given via `--direction_layer`), and saves it as
a **steering direction in raw activation space** to
`probe_output/probe_results/probe_direction_<representation>_<hand>_layer<N>.npz`
(the layer is always part of the filename, so fitting several layers in a
row never overwrites the previous one -- see `direction_path_for_layer`):
the fitted pipeline (`StandardScaler` -> `PCA` -> `Ridge`) is a linear map
from activations to `(sin, cos)`, so the chain rule gives a Jacobian whose
two columns are the raw-activation-space directions that increase the
sin- and cos-readouts -- exactly what Experiment B steers along.
`probe.py::apply_saved_probe` recomputes the exact predicted angle from any
raw hidden-state vector using this same saved pipeline, which `intervene.py`
uses to verify a steering intervention actually moved the probe's internal
readout.

**`--direction_layers`** fits and saves ONE direction PER layer in a
comma-separated list, in one command -- needed for Experiment B's per-layer
image-token steering sweep, which needs a direction at every layer in its
readout window, all fit on the SAME representation the steered positions
actually are (`hidden_meanpool` -- mean-pooled over image-token positions;
NOT `hidden_last`, which is the final-token representation the *earlier*
version of Experiment B steered):
```
python probe.py --stage direction --direction_representation hidden_meanpool \
    --direction_hand minute --direction_layers 14,16,18,20,21,22,24
```
Overrides `--direction_layer` (singular) if both are given.

### `intervene.py` (Step 3)

Two experiments testing, causally, whether the angle information that
probing finds is ever actually *used*. Both reuse `probe.py`'s model
loading, vision-module/image-token-id finding, and vision-encoder hook
(imported, not copy-pasted), plus `eval_behavior.py`'s answer parser.
Run with `--experiment a` / `--experiment b` / `--experiment both` (default).

**Experiment A -- activation patching between clocks.** For a pair of clocks
(A, B) with the same hour but minutes at least `--min_gap` (default 15)
apart: cache B's full per-position hidden states at every layer, then run A
while a hook *replaces* the hidden state at a chosen layer and set of token
positions with B's -- and check whether A's stated minute moves toward B's.
Swept over every layer (0 = the embedding layer / input to the first
decoder block, 1..36 = each decoder block's output -- the same indexing
`output_hidden_states=True` uses) and three position sets (`image_tokens`,
`final_token`, `all_positions`), plus a **vision-encoder ceiling condition**
that replaces the whole image representation the LLM actually consumes,
instead of a single LLM layer (if swapping the *entire* visual
representation doesn't move the answer, nothing downstream will). Which
mechanism captures/replaces that representation is controlled by
`--vision_method` (`auto` / `get_image_features` / `layer0_embed`) -- see
the `--verify` section below for why this took three rounds to get right,
and why the default no longer trusts `get_image_features`. Two controls,
run on the same grid: patching from
a **same-minute** clock (should change nothing, since the ground truth is
unchanged) and patching in **matched-norm random noise** (isolates "does
perturbing this position at all matter" from "does B's specific content
matter"). Outcome measures per trial: the patched minute, whether it moved
*toward* B's minute (`circular_dist_minutes` decreased vs. the unpatched
baseline), a 0-1 **shift score** (how much of the gap between A and B's
minutes closed -- not clipped, so overshoot/backward movement are visible),
and whether the answer changed at all. **A layer/position patch is only
called causally load-bearing if it moves the answer clearly more than its
own noise and same-minute controls at that same layer** -- not against an
assumed 50% chance level (see the printed summary for why: when A and B are
near-maximally far apart, even a uniformly random perturbation has good
odds of landing "closer" by pure geometry).

**Experiment B -- steering along the probe direction, at the IMAGE-TOKEN
positions.** Loads one direction per layer from `--direction_dir` (saved by
`probe.py --stage direction --direction_representation hidden_meanpool
--direction_layers ...` -- see "WHERE THE MINUTE ACTUALLY LIVES" below for
why the position AND the representation this steers changed from an
earlier version). For each trial image and each layer in `--steer_layers`
(default: the readout window found by the transfer analysis, `14,16,18,
20,21,22,24`), the steering target is `(true_minute + --target_offset) %
60` (default: diametrically opposite). The direction vector for that
target is `w_sin * sin(target) + w_cos * cos(target)`, normalized, then
added -- scaled by `alpha` times the *mean* residual-stream norm across
that image's own image-token positions at that layer, so alpha is
self-normalizing -- **uniformly to every image-token position** (not just
the final token; adding the same delta to every position shifts their MEAN
by exactly that delta, so the probe-readout check below can reuse that
without an extra forward pass). Swept over `--alphas` (default
`-2,-1,-0.5,-0.25,0,0.25,0.5,1,2`). Three directions, all run through the
identical per-layer/alpha grid:
  - `probe_direction`: points toward the target minute -- the thing under test.
  - `random_direction`: one fixed random unit vector, reused everywhere, for
    an apples-to-apples "does the *specific* direction matter" control.
  - `own_angle_direction`: points toward the clock's own *true* minute
    (not the target). Since the representation already encodes something
    close to that (R^2 ~0.96), steering toward it should be close to a
    no-op -- if it moves the answer about as much as `probe_direction`
    does, the intervention is just generically disruptive at that
    magnitude, not doing anything specific to the minute. `random_direction`
    alone can't catch this (a random vector almost certainly points nowhere
    near either angle).

Two things are measured per trial: (1) whether the *stated* minute moved
toward the target, same shift-score machinery as Experiment A; and (2)
whether the *probe's own readout* (recomputed via `apply_saved_probe` on
the steered mean-pooled image-token vector) moved toward the target. This
separates two very different outcomes that look identical from the
outside: "steering failed to move the representation" vs. "the
representation moved but the model's output ignored it" -- if (2) tracks
alpha closely while (1) stays flat, it's the second one. Each trial also
reports the perturbation's norm relative to each image-token position's
OWN residual-stream norm (`pert_rel_norm_mean/min/max` in the trials CSV,
`pert/resid` in the printed summary) -- by construction the *mean* ratio
equals `alpha`, but individual positions' norms vary, so the min/max show
how uneven the *relative* disruption actually is across positions, not
just whether `alpha` was chosen sanely.

**NOT implemented:** steering only the image tokens nearest the minute
hand's tip, rather than uniformly across all of them (an option that was
considered). This needs a reliable pixel-to-patch-token mapping --
this model's vision patchification grid, folded through matplotlib's
default subplot-to-pixel layout for `clocks.py`'s renders -- that isn't
established anywhere in this codebase, and getting it wrong would silently
steer the wrong tokens, which is worse than not having the option at all.

Both experiments print a **time estimate** partway through their first few
trials (measured, not guessed) before committing to the full sweep, and
support `--max_pairs` (cap trial count) and `--layers` (Experiment A: a
comma-separated layer subset, e.g. `0,1,21,36`) for a quick smoke test.
Output: `intervene_output/experiment_a_trials.csv` (every individual
trial) / `experiment_a_summary.csv`+`.txt` (aggregated per layer x
position-set x condition) / `experiment_a_layers.png`, and the equivalent
`experiment_b_*` files.

**The "moved toward the true minute" metric is confounded, and there's a
second metric that isn't.** The model states the true minute correctly only
~2-3% of the time even when looking straight at the source clock
(unpatched) -- so comparing a patched/steered answer to the *true* minute
is largely testing that baseline failure rate, not the intervention. This
shows up starkly on the vision-encoder ceiling condition: swapping the
*entire* visual representation changes A's answer ~97% of the time, but
only "moves toward B's true minute" ~38% of the time -- not because the
intervention is weak, but because B's *own unpatched answer* is itself
rarely the true minute, so there's little truth for a successful transfer to
move toward.

The fix: **transfer-to-baseline** metrics compare the patched/steered
answer to what the model *itself* says, unpatched, about the patch
source/target -- not to ground truth. For Experiment A: `exact_transfer` /
`minute_transfer` / `hour_transfer` compare patched-A's answer to B's own
baseline answer (or, for `same_minute` trials, the same-minute partner's
baseline; noise reuses B's baseline so it's comparable to `real_b`
apples-to-apples). These are restricted to pairs where A's and the target's
*baseline* answers already differ -- when they already agree (common, e.g.
the model defaulting to `:30`), "transfer" would be trivially "successful"
regardless of what the patch did, so those pairs are excluded and the
exclusion rate is reported per condition. For Experiment B:
`minute_transfer_to_target` / `hour_transfer_to_target` /
`exact_transfer_to_target` compare the steered answer to the model's own
unpatched answer for a *real, SAME-HOUR* clock image that actually shows
the target minute (`find_real_image_with_hour_minute`, one extra
`run_baseline` call per trial image, reused across every layer/alpha/
direction). Same hour is required (not just the target minute) because
steering is only supposed to move the *minute* representation -- comparing
against a different-hour image would deflate `exact_transfer`/
`hour_transfer` for a reason that has nothing to do with whether steering
worked. `data_balanced` only has ~8 images per minute spread randomly
across 12 hours, so a same-hour match often doesn't exist; when it
doesn't, that trial's transfer columns are `NaN` rather than silently
falling back to a different-hour comparison -- the printed summary and the
trials CSV report how many trials actually got a usable target. Both
experiments keep the old "toward true minute"/"toward true target" numbers
too, clearly labeled, since they're still meaningful for framing (e.g.
"the model rarely states the truth even when it *should* transfer") -- but
the transfer-to-baseline numbers are the ones that isolate the
intervention's effect. `print_experiment_a_summary` and
`print_experiment_b_summary` print both tables side by side with this
distinction spelled out; `intervene.py`'s module docstring and the summary
output itself carry the same caveat so it isn't lost outside this README.

**WHERE THE MINUTE ACTUALLY LIVES (n=60 finding that changed Experiment
B).** The transfer-to-baseline metric above, applied to the completed n=60
Experiment A run and restricted to pairs where A's and B's own STATED
minutes differ (n=36), overturned an earlier "causally inert" reading of
the same data: patching clock B's hidden states into A's **image-token
positions** makes A's stated minute become B's own stated minute **100% of
the time at layers 0/8/16, 92% at layer 21, 61% at layer 24, and 0% at
layer 36**. Patching the **final-token position** transfers the minute
**0% of the time at every layer**. So the stated minute is read out of the
image-token positions somewhere in a window around layers 16-24; after
that window it lives elsewhere -- and it was never at the final token at
all, which is exactly where the earlier version of Experiment B was
steering. **That's why Experiment B now steers image-token positions,
using directions fit on mean-pooled image-token activations, swept over
that readout window** (see the Experiment B description above) -- its
earlier final-token null result wasn't evidence steering doesn't work, it
was steering the wrong position.

The **layer-36 (0% transfer) result is a KV-cache mechanics artifact, not
evidence layer 36 doesn't matter**: the patch is only ever applied during
the single prefill forward pass, and this transformers version computes
attention/KV-caching for each decoder block from *that block's own
unpatched input* -- patching the *last* block's *output* changes the
residual stream at the image-token positions, but there is no block
downstream of the last one left to re-attend to those positions, so the
patch never reaches the logits for any generated token, first or later.
`print_per_layer_transfer_table_a` flags this explicitly next to the
model's actual final-layer row (passed as `num_layers`, or
`NUM_DECODER_LAYERS_HINT` as a fallback when `--analyze_only` hasn't
loaded the model to check directly) rather than letting it read as "this
layer doesn't matter."

**The per-layer curve is the primary result now, not a single "best
layer."** `summarize_per_layer_transfer_a` / `print_per_layer_transfer_table_a`
print a `to_B` / `stay_A` / `other` breakdown for EVERY swept layer (not
just the best one), restricted to pairs where A's and the target's stated
MINUTES differ (a stricter, minute-only version of the exact/hour-transfer
restriction above): `to_B` = patched minute equals the target's baseline
minute (the causal-transfer signal), `stay_A` = patched minute equals A's
own baseline minute (patch had no visible effect), `other` = neither (the
patch changed the answer, but not to a value either baseline predicts).
These three sum to ~100% of usable trials per row. Written into
`experiment_a_summary.txt` alongside the other two Experiment A tables,
and saved as `experiment_a_per_layer_transfer.csv`.

**A finer Experiment A sweep, for re-checking the readout window
specifically**, without re-running the full 0-36 sweep or Experiment B:
```
python intervene.py --experiment a --layers 14,16,18,19,20,21,22,23,24,26
python intervene.py --experiment a --layers readout_window   # identical, shorthand
```
(`--layers` already accepted any comma-separated layer list before this;
`readout_window` is just a named shorthand for that specific list, added
for convenience -- see `READOUT_WINDOW_LAYERS_A`.)

**Replicating a finding on FRESH pairs (e.g. checking a cross-model
difference found by looking at the data holds on pairs that weren't part of
that look).** `--seed` fully determines pair selection AND the same-minute
partner/noise draws for a run (one `np.random.RandomState(seed)` threads
through all of it) -- but pair selection is a **stable, seed-extending
sequence**: `build_pairs(df, n_pairs=100, seed=S)` starts with the exact
same pairs as `build_pairs(df, n_pairs=40, seed=S)`, just continues further.
So asking for MORE pairs at the SAME seed as an earlier run does NOT give
you a fresh sample -- it reproduces that run's pairs as a prefix. A
DIFFERENT seed reduces overlap but doesn't guarantee zero (both draws pull
from the same finite pool -- `data_balanced/`'s 480 images give ~226 total
extractable same-hour, `--min_gap`-apart pairs, verified directly against
the real dataset).

For a real replication, use **`--exclude_pairs_from <prior_trials.csv>`**:
skips any (a_file, b_file) pair already present there (order-insensitive --
swapping which image is "A" vs "B" is the same pair), and keeps searching
until it finds the full `--n_pairs` requested that are genuinely new, rather
than silently returning fewer. Every trial row also now saves `seed`, so a
run's provenance is recoverable from its own CSV. Point `--out_dir` at a
separate folder so the replication run can't collide with the original
(writes are unconditional `to_csv` -- no append/versioning -- and `main()`
prints a loud warning if `experiment_a_trials.csv` already exists at the
resolved output path, but doesn't refuse to overwrite it):
```
python intervene.py --experiment a --model_id Qwen/Qwen2.5-VL-3B-Instruct \
    --exclude_pairs_from intervene_output/qwen2.5-vl-3b/experiment_a_trials.csv \
    --n_pairs 100 --seed 1 --out_dir intervene_output_replication
```

**`analyze_replication.py`** then runs the actual pair-level comparison: for
each model, restricts to `condition=real_b`, `position_set=image_tokens`,
layers with `relative_depth` inside a fixed window (default 0.60-0.73), and
pairs where THAT model's own A/target baseline minutes differ; averages
`minute_transfer` ("to_B") per pair across the window's layers (NaN layers
skipped, not counted as 0); then compares the two models' pair-level means
with a two-sided permutation test and reports bootstrap CIs for each mean
and their difference:
```
python analyze_replication.py \
    --model_a_name qwen2.5-vl-3b --model_a_csv intervene_output_replication/qwen2.5-vl-3b/experiment_a_trials.csv \
    --model_b_name qwen2.5-vl-7b --model_b_csv intervene_output_replication/qwen2.5-vl-7b/experiment_a_trials.csv \
    --rel_depth_min 0.60 --rel_depth_max 0.73
```

**`--analyze_only`** re-derives Experiment A's transfer-to-baseline summary
from an already-saved `experiment_a_trials.csv` without re-running the
(expensive, GPU-bound) sweep -- useful for a run that finished before this
metric existed, or just to re-print/re-save the summary. If the CSV already
has the `a_baseline_*`/`b_baseline_*` columns, this is a CPU-only,
seconds-long re-analysis that doesn't load the model at all. If it doesn't
(an older run), pass **`--recompute_baselines`** to backfill them cheaply:
one `run_baseline` (no patching) `generate()` call per unique image
filename referenced in the CSV, deduplicated -- much cheaper than redoing
the full sweep. Note that an old CSV's `patched_hour`/raw patched-answer
text was never saved (only `patched_minute` was), so `exact_transfer`/
`hour_transfer` can't be recovered retroactively for it this way -- only
`minute_transfer` can; `--analyze_only` prints this limitation explicitly
rather than silently omitting or fabricating the missing columns. Example:
`python intervene.py --analyze_only --recompute_baselines --out_dir intervene_output`.

**`--verify`** exists because a clean null result (patching/steering doesn't
move the answer) and a silently broken hook (patching/steering doesn't run
at all) look IDENTICAL in the experiment output -- and a broken hook is by
far the likelier explanation for a suspiciously total null (e.g. the
vision-encoder ceiling condition showing exactly 0% answer-change across
every trial). `--verify` checks the mechanism directly, independent of the
experiment logic: for a few (A, B) pairs, it (1) confirms the vision-encoder
swap actually writes a different tensor (reported as a relative L2
difference, not a boolean) and that the difference propagates into the
LLM's hidden states (checked at the embedding layer and one layer
downstream -- if that's bit-identical, the hook isn't reaching the forward
path used for generation); (2) runs a maximally aggressive version of the
same intervention -- zeroing the vision output entirely, and separately
replacing it with a random-noise image's -- and confirms the ANSWER changes
at all; and (3) for Experiment A's decoder-layer patching, confirms the
patched positions actually differ downstream of the patched layer (checked
one layer down and at the final layer) and reports what fraction of
sequence positions each position set covers, so a silently-empty
`image_tokens` mask can't hide. Ends with a blunt PASS/FAIL verdict, plus
`verification_report.txt` / `verification_vision_swap.csv` /
`verification_decoder_patch.csv` saved into `--out_dir` so every result
carries its own evidence. Combine with `--experiment none` for a fast
standalone check (a few pairs, no full sweep), or with a real experiment run
to verify and produce results in one command.

**`--verify` earned its keep -- three times -- before the vision path was
trusted, and `get_image_features` interception ultimately lost:**

- **Round 1:** FAIL on the vision path (decoder-layer patching was fine).
  The captured tensor *did* differ between images (rel L2 diff 0.34), but
  the LLM's layer-0/1 hidden states at image-token positions were
  bit-identical, and neither extreme test (zeroing the vision output,
  swapping in a random-noise image) changed the answer. Root cause: this
  transformers version merges `get_image_features(...).pooler_output` into
  `inputs_embeds`, produced by extra processing *downstream* of the vision
  tower's own forward output; hooking the tower directly (the original
  approach, and what `probe.py`'s Step 2 extraction still does) captures a
  real tensor that simply isn't the one the LLM reads. Fix: monkey-patch
  `get_image_features` itself instead of the tower.
- **Round 2:** that fix STILL failed --verify, differently: "get_image_features()
  could not be captured", every pair. `get_image_features` turned out to be
  defined on *two* separate Python objects -- the top-level
  `Qwen2_5_VLForConditionalGeneration` wrapper AND the inner
  `Qwen2_5_VLModel` it wraps -- and the call that actually matters goes
  through the inner one. Patching only the outer object (found first by a
  `hasattr` check) had zero effect on the inner object's own,
  independently-resolved attributes. Fix: patch *every* object in the
  hierarchy that defines `get_image_features` (`find_all_image_features_owners`),
  bound per-instance with `types.MethodType`, and track which one actually
  fires.
- **Round 3:** with the right owner *and* field finally patched --
  confirmed firing ("get_image_features() on model.model fires correctly"),
  confirmed the captured tensor differed (rel L2 0.34) -- --verify STILL
  found layer-0/1 hidden states bit-identical. The merge step evidently
  keeps a reference to something other than what the patch mutates; *why*
  was not chased further. **`get_image_features` interception was retired**
  as the default rather than debugged a fourth time. `intervene.py` now
  defaults to (and `--verify` confirms) **`layer0_embed`**: patching
  `hidden_states[0]` at the image-token positions directly, via a plain
  PyTorch forward hook on the first decoder layer -- the exact mechanism
  the decoder-patch sweep already uses and has repeatedly verified
  propagates correctly (diffs 0.38 -> 0.50 through to the final layer).
  This targets the same tensor the LLM consumes regardless of where, or
  whether, `get_image_features` is involved at all.

**Current state:** `--vision_method` is `{auto, get_image_features, layer0_embed}`
(default `auto`, which now resolves to `layer0_embed` without attempting
`get_image_features` at all -- three failed verification rounds was treated
as a real result about this transformers version, not noise to average
over). `get_image_features` remains available as an explicit,
separately-verified opt-in (`--vision_method get_image_features`) for
future retries (e.g. after a transformers upgrade) but is not trusted by
default. Every summary and verification report states which mechanism
produced its vision-ceiling numbers, plus the transformers version, so a
reviewer sees this was checked rather than assumed -- see
`print_experiment_a_summary`'s "vision-ceiling mechanism:" line and
`run_verification`'s printed/saved report.

All three rounds were re-verified locally against fake models built to
reproduce each exact bug shape (round 1: an object exposing both
`.last_hidden_state` and `.pooler_output`, only the latter consumed
downstream; round 2: a decoy `get_image_features` on the outer object wired
to raise if ever called, plus a scenario where neither object's method
fires at all; round 3: a model where `get_image_features` fires and the
replaced tensor genuinely differs, but the merge step discards the return
value and recomputes independently -- confirming `--verify` correctly
reports FAIL for `get_image_features` against it, and PASS for
`layer0_embed` against the identical model) before trusting any fix against
the real one. See the "Caveat" note under Probing above for what this
means for Step 2's `vision_encoder` R².

### `heads.py` (Step 4)

The replicated finding above says *where* (which relative-depth window, at
image-token positions) the minute is causally read out, and that 7B reads
clocks much better than 3B at the same relative depth. It says nothing
about *which components* do the reading, or whether the 3B/7B gap shows up
as more heads doing the job, more concentrated heads, or heads at a
different point within that window. `heads.py` answers this with the same
paired activation-patching design as Experiment A, but patches one
attention head's output at a time instead of the whole residual stream.

**Mechanism.** Every attention module in this project's supported model
families (confirmed directly from the installed transformers source for
Qwen2.5-VL, shared by the rest via the same `ALL_ATTENTION_FUNCTIONS`
refactor) concatenates all heads' outputs along the last dimension and
applies a single `o_proj` linear layer; head `h` occupies columns
`[h*head_dim:(h+1)*head_dim]` of `o_proj`'s input. `heads.py` registers a
`forward_pre_hook` on `o_proj` (found by the same reflection pattern
`adapters.py` uses for decoder layers, not a hardcoded attribute name) and
replaces just one head's column slice, at the image-token positions, with
the source clock's cached value at that same slice -- everything else
(pair-building, exclusion, matched noise, the same-minute control, the
transfer-to-baseline metric) is reused unmodified from `intervene.py` and
`analyze_replication.py`.

**Sweep.** For each (A, B) pair, every head at every layer in `--layers` is
patched under three conditions (real B, same-minute B, matched-norm noise),
and `to_B` (patched minute == B's own stated minute, restricted to pairs
whose baselines actually differ) is computed per (layer, head) cell against
a Bonferroni-corrected permutation test, then plotted as a layer x head
heatmap of `to_B minus noise`.

**Attention inspection.** For the top cells found above, `heads.py` also
reports what fraction of that head's attention (from the answer position)
lands on image vs. text tokens, by forcing `eager` attention for one
forward pass (SDPA/FlashAttention2 don't return attention weights at all).
**This is image-vs-text mass only, never a spatial claim** -- there is no
verified pixel-to-patch-token mapping in this project, so "attends to the
minute hand" is not a claim `heads.py` makes or supports.

**`--verify` is required before trusting any sweep result**, same standard
as `intervene.py`: it confirms the patched head's `o_proj` input actually
changed at the target columns/positions, that this propagates to a
downstream layer and the final hidden state, and that an extreme test (all
heads zeroed at one layer) moves the answer at all -- failing loudly
otherwise. This caught a real bug during development: every call site was
passing `find_attention_modules`'s return value (the attention module
itself) directly to the patching hook, instead of that module's `.o_proj`
child -- so the hook patched the *pre*-attention residual stream, not the
per-head post-attention tensor. Against a fake model built to reproduce
this project's own round-3 Qwen bug shape (o_proj fires but its output is
discarded and recomputed independently), this bug made the patch leak
through anyway, since it never went through the discarded path in the
first place -- `--verify` initially reported PASS for a model it should
have failed. Fixed by patching `attn_module.o_proj` everywhere (matching
what `capture_head_inputs` already did correctly); re-verified against the
same fake broken model, which now correctly reports FAIL
(`diff_final == 0.0` at every head, extreme test doesn't move the answer).

**Cost control.** Heads x layers x pairs explodes fast --
`--max_pairs`/`--max_heads`/`--layers` (comma-separated absolute indices or
`rel:f1,f2,...`) support smoke tests, and the sweep prints a measured
time estimate (not guessed) after its first few trials. As with
`intervene.py`, **run a tiny smoke test first** to get a real per-trial
number for the actual model/GPU before committing to a full run:

```
python heads.py --model_id Qwen/Qwen2.5-VL-3B-Instruct \
    --layers 20,21,22 --max_pairs 1 --max_heads 2 \
    --verify --out_dir heads_output_smoke
```

Then scale `--n_pairs` from the printed estimate to fit your time budget.
Recommended order for a real run (this has NOT yet been run on real
weights -- only tested against fake models offline; treat these as
starting points to adjust once the smoke test reports real timing):

```
# 1. POSITIVE CONTROL first, standalone -- confirms the o_proj-hook path
#    reaches generation at all, before spending time on anything finer.
#    Cheap (--all_heads_pairs, default 8) and prints PASS/FAIL-style
#    interpretation, not just a number.
python heads.py --model_id Qwen/Qwen2.5-VL-3B-Instruct \
    --layers 20,21,22,23,24,25,26,27,28 --all_heads --verify --out_dir heads_output

# 2. COARSE pass with --head_groups: 16 heads/layer -> 4 groups of 4 --
#    4x fewer cells than per-head (gentler Bonferroni correction, a much
#    larger per-test effect since each "head" is really 4 heads together).
python heads.py --model_id Qwen/Qwen2.5-VL-3B-Instruct \
    --layers 20,21,22,23,24,25,26,27,28 --head_groups 4 --n_pairs 20 \
    --verify --out_dir heads_output

# 3. CONFIRM narrow: --head_range zooms into whichever group's cell(s)
#    showed an effect in step 2, sweeping those heads individually (no
#    --head_groups) -- far fewer cells than the full grid, so a MUCH
#    smaller --n_pairs is enough for a properly powered result there
#    (the power note tells you exactly how many).
python heads.py --model_id Qwen/Qwen2.5-VL-3B-Instruct \
    --layers 20,21,22,23,24,25,26,27,28 --head_range 8,12 --n_pairs 100 \
    --verify --out_dir heads_output

# Qwen2.5-VL-7B: same flow, 28 heads/layer (fewer layers, more heads)
python heads.py --model_id Qwen/Qwen2.5-VL-7B-Instruct \
    --layers 15,16,17,18,19,20,21,22 --all_heads --verify --out_dir heads_output
python heads.py --model_id Qwen/Qwen2.5-VL-7B-Instruct \
    --layers 15,16,17,18,19,20,21,22 --head_groups 4 --n_pairs 12 \
    --verify --out_dir heads_output
```

Every command includes `--verify`, which runs and prints/saves its
PASS/FAIL report *before* the sweep starts (same convention as
`intervene.py`: it does not hard-abort the sweep on FAIL, so check the
printed verdict yourself) -- do not trust `heads_summary.csv` or
`heads_heatmap.png` from a run where `--verify` didn't report PASS.

**Positive control (`--all_heads` / automatic on every sweep).** A real run
found every INDIVIDUAL head giving EXACTLY 0.0% to_B for real_b,
same_minute, AND noise alike. A perfect zero across all three conditions
is ambiguous: it could mean the minute genuinely needs many heads acting
together (no single head's patch moves the answer -- a real finding), or
it could mean the head-patching path is broken somewhere between the
`o_proj` hook and generation, so nothing patched through it ever reaches
the answer (a bug, not a finding) -- and `--verify` can't tell these apart,
since it only confirms tensors differ and propagate to hidden *states*, not
that a maximal patch can move the *answer*. `run_all_heads_control` patches
ALL heads at once (image-token positions) on a handful of pairs and reports
the resulting to_B rate: near-0% everywhere means investigate the mechanism
before trusting anything finer; a nonzero rate (context: intervene.py's own
whole-residual-stream patch -- a larger intervention than this one -- found
~87% at 3B's layer 22) means the path works and an individual-head null is
real. This runs automatically at the top of every sweep; `--all_heads` runs
it standalone (skipping the full sweep) for a quick check before committing
to `--layers`/`--head_groups` choices.

**`--head_groups N` / `--head_range START,END` (the two-stage flow).** The
power note above makes single-head sweeps of a full layer range
unaffordable on a Kaggle T4 (~245 pairs/cell at 144 cells). `--head_groups
N` splits each swept layer's heads into N contiguous groups and patches a
whole group at once -- e.g. `--head_groups 4` on 16 heads/layer means 4
groups of 4, cutting cells (and the Bonferroni penalty) 4x and giving each
test a much larger intervention to detect. `heads_summary.csv` then reports
`head_start`/`head_end`/`n_heads_patched` alongside `head` (a group's own
start index), and the heatmap/ranked table label ranges like `8-11` instead
of a single number. Once a group shows an effect, `--head_range 8,12` (no
`--head_groups`) restricts the NEXT run to just that region, swept
head-by-head -- far fewer cells than the full grid, so a properly powered
confirmation pass is affordable (`--head_range`+`--head_groups` together
also works, for an intermediate zoom level). Note `--inspect_attention` is
skipped automatically when `--head_groups` is active -- a group's attention
pattern doesn't reduce to a single head's without a design decision this
project hasn't made; re-run with `--head_range` on individual heads to
inspect attention.

**Statistical power -- read this before trusting a coarse pass's numbers.**
A real Kaggle run at `--max_pairs 10` came back with every cell showing
0%/p=1.0000, which read like a clean null result but was actually an empty
one: only 2 of the 10 pairs had A's and the target's *stated* (model-
predicted, not ground-truth) minutes differ -- the restriction every
summary cell applies (`compute_transfer_columns`' `minute_baselines_differ`)
-- so there was essentially no data behind those numbers. Three things now
guard against reading an underpowered cell as a measurement:

- **Before the sweep starts**, `run_experiment_heads` cheaply predicts how
  many pairs will actually be usable (one unpatched baseline `generate()`
  call per unique image -- reusing `intervene.py`'s
  `recompute_baselines_for_files`, far cheaper than the sweep itself) and
  prints a loud warning if fewer than ~30 are predicted usable, with the
  fix (raise `--n_pairs`, not just `--max_pairs`, which only truncates the
  pool `--n_pairs` builds).
- **In `heads_summary.csv`/the printed report**, any (layer, head) cell
  with fewer than 20 usable pairs is marked `underpowered` and excluded
  from the ranked table, the concentration block, `compare_heads_across_models`,
  and `inspect_top_heads`'s head selection -- its raw (unreliable) numbers
  stay in the CSV, but nothing downstream treats them as a finding. An
  all-underpowered run reports that plainly instead of a misleading ranked
  table.
- **A printed power note** (both before the sweep and in the final summary)
  states, for THIS run's actual (layer, head) cell count and Bonferroni
  correction, the minimum usable pairs per cell needed to reliably detect a
  20-point real_b-vs-noise difference (conservative worst-case estimate,
  two-proportion z-test, 80% power). For the 3B command above (9 layers x
  16 heads = 144 cells), that number is **~245 pairs per cell** -- meaning
  `--n_pairs 20` (chosen for a ~2 hour Kaggle T4 budget, not for Bonferroni
  significance) is a **coarse screening pass for spotting candidate heads
  from the heatmap, not a statistically powered claim about any single
  cell**. Narrowing `--layers`/`--max_heads` to a handful of candidates
  found this way for a follow-up confirmation run drops the requirement
  sharply (1 cell needs only ~99 pairs at the same alpha/power/delta) --
  screen broad and cheap, then confirm narrow and adequately powered.

**A real Kaggle run of the positive control then came back 0% at layer 22
on 3B**, vs. intervene.py's ~87% for a full residual-stream patch at the
same position. That prompted a closer look, which found one real, confirmed
bug and motivated two independent strengthenings:

- **A real off-by-one, confirmed empirically, not just by re-reading
  docstrings**: `--layers L` was silently patching what intervene.py calls
  layer `L+1` (`find_attention_modules`'s own indexing has `attn_modules[i]`
  = decoder block `i`'s attention, whose *output* is `hidden_states[i+1]`,
  but every call site indexed it directly against intervene.py's
  `hidden_states`-index convention). Confirmed by patching "layer 2" both
  ways on an identical fake model and checking which `hidden_states` index
  actually changed first: intervene.py's `patched(layer=2)` changed index
  2; this file's (old) code changed index 3. Fixed via a new
  `attn_module_for_layer` helper, which also now raises a clear error for
  layer 0 (embeddings -- this file has no attention module to patch there)
  instead of silently wrapping to the last layer. This alone probably
  doesn't explain a full 87%->0% collapse (layer 22 shifting to 23 is still
  well inside the 20-28 readout window), but it's a real bug, now fixed --
  **the README's own recommended `--layers` numbers were always intended to
  match intervene.py's, so they're unchanged, but now actually correct.**
- **`--verify` was comparing its own pre-hook's return value to itself**
  (a second pre-hook chained after `head_patched`'s), which only proves the
  hook *fired*, not that its effect survived into `o_proj`'s real
  computation -- a pre-hook that mutates a detached copy without returning
  it, or gets silently overridden, would look identical to a working one.
  `verify_head_patch` now ALSO checks, via a genuine `forward_hook` (a
  different PyTorch mechanism entirely, confirmed directly against
  `accelerate`'s source to still see the true consumed input even under
  `device_map="auto"`'s `.forward`-monkey-patching): does `o_proj`'s
  actually-consumed input match what was intended, and does its actual
  output match a from-scratch recomputation with its own weight? Both
  checks passed for the fake working AND broken cases alike -- for the
  broken case, they correctly show `o_proj` computes right but gets
  discarded downstream, which is a different (and already-caught) failure
  mode than the hook being inert.
- **`run_all_heads_control` now asserts, hard** (raises, not just prints),
  that the answer *changes at all* from baseline on most (>=50%) real_b
  trials -- more basic than `to_B`, which could in principle read 0% even
  from a working mechanism (the answer moves, just not to exactly B's
  minute). A mechanism where the answer never moves fails this immediately.

**This does not rule out a real finding**: patching one layer's attention
contribution alone (even all heads) is a smaller intervention than
intervene.py's whole-residual-stream patch (which also overwrites the
incoming residual and that layer's MLP contribution) -- if `--verify`
passes, the two new independent checks are near-zero, and the
answer-changed assertion passes, but `to_B` still comes back near 0%, that
combination is real signal (the minute needs more than attention-at-one-
layer alone), not evidence of a bug.

**That is exactly what the corrected `--verify` then showed on the real
model**: `diff-vs-intended` = 0.0000 and `diff-output-vs-expected` = 0.0002
-- `o_proj` genuinely consumes the patched input and computes correctly
from it -- and `diff-at-final-layer` = 0.05-0.07, so the change DOES
propagate to the prefill pass's last hidden state. The hook mechanism
itself is cleared. Yet zeroing all 16 heads at layer 12 left the answer
identical, and the positive control moved the answer on only 6% of 72
trials across 9 layers -- so the patch lands and propagates, but generation
is unaffected. Two hypotheses followed:

- **The KV cache.** Traced directly against the installed transformers'
  `Qwen2_5_VLAttention.forward`: `q/k/v_proj` all read this layer's *input*
  hidden_states, and `past_key_values.update(...)` (the cache write)
  happens *before* `o_proj` is even called -- so patching `o_proj`'s input
  can never retroactively change what got cached for the patched layer
  itself, only what LATER layers compute (which the nonzero `diff_final`
  confirms happens correctly, within the same prefill pass). `head_patched`
  only ever patches the prefill call by design (the guard intentionally
  skips single-token decode steps -- "the prefill pass already baked in
  whatever effect this patch has via the KV cache"), so caching mode should
  not, by this reasoning, change whether the first generated token's logits
  reflect the patch. That's an argument from reading the source, not proof
  -- so `generate_answer`/`run_all_heads_control`/`run_experiment_heads`/
  `--verify` all now accept `use_cache`, exposed as **`--no_cache`**
  (`use_cache=False`: every decode step recomputes from scratch, no cache
  at all) for a direct empirical test: **run `--all_heads --no_cache` at
  the same layers and compare to the cached run.** If the answer moves
  under `--no_cache` but not otherwise, the cache is implicated despite the
  mechanics above. This hasn't been run yet -- it needs your Kaggle GPU.
- **Too small a perturbation.** If `--no_cache` changes nothing, the
  leading explanation becomes: one layer's attention contribution, even
  summed over all its heads, is simply a smaller perturbation (0.05-0.07
  relative L2 at the final hidden state) than intervene.py's
  whole-residual-stream patch, too small to flip this model's
  greedy-decoding argmax on this prompt -- a real, legitimate finding about
  *how* the minute is read out (spread thin across layers/positions, not
  concentrated in one layer's attention alone), not a bug.

**What to run next**:
```
python heads.py --model_id Qwen/Qwen2.5-VL-3B-Instruct \
    --layers 20,21,22,23,24,25,26,27,28 --all_heads --no_cache --out_dir heads_output
```
Compare its per-layer `to_B(real_b)` and the answer-changed fraction
against the cached run you already have. If `--no_cache` moves the answer,
the cache is confirmed as the cause and patching needs to apply at every
decoding step (or disable caching) rather than prefill-only. If not, this
project should record "attention-at-one-layer is too small a lever" as the
finding and move to a full-residual-stream analogue of this sweep (patch
the WHOLE hidden state at one layer, per intervene.py's own mechanism,
restricted to a single layer at a time) as the next experiment, rather than
continuing to chase this as a bug.

## Multi-model replication

Every finding above was established on Qwen2.5-VL-3B-Instruct alone. To
check it's not specific to that one model, every script now runs against
any model with an **adapter** in `adapters.py`: `QwenVLAdapter` (also
`Qwen2.5-VL-7B-Instruct` -- same architecture, bigger checkpoint),
`Gemma3Adapter` (`google/gemma-3-4b-it`), and `InternVLAdapter` (also
`InternVL3-8B` -- `OpenGVLab/InternVL3-2B`/`-8B`, a different vision
encoder and, depending on checkpoint size, a different LLM backbone).

**`adapters.py`** gives every script the SAME interface (`load`,
`build_inputs`, `generate_answer`, `image_token_positions`,
`decoder_layers`, `vision_module`, `image_features_owners`) instead of each
one hardcoding Qwen's chat template and generation conventions. Much of
this was already model-agnostic by accident: `find_decoder_layers`/
`find_all_image_features_owners` scan the module tree by CLASS NAME
PATTERN (`"...DecoderLayer"`, a callable `get_image_features`), not a
hardcoded attribute path -- confirmed to match `Qwen2DecoderLayer`,
`Gemma3DecoderLayer`, and (InternVL's inner LLM) `Qwen2DecoderLayer`/
`LlamaDecoderLayer` alike, all without per-model code. What genuinely
differs per model: how to build a prompt+image into inputs, how to decode
a generated answer, and how to find the image-token id -- see each
adapter's docstring in `adapters.py` for exactly what was verified against
this environment's installed transformers source (Gemma3) or the model's
actual downloaded custom code (InternVL) vs. what's still unverified
against real weights.

**Trust levels, read before using a non-Qwen adapter for anything that
matters:** `QwenVLAdapter` is the exact code this project has run and
verified since round 1, just relocated -- unchanged behavior (regression-
tested against a fake model in `test_adapters_qwen_regression.py`).
`Gemma3Adapter`/`InternVLAdapter` were built by reading real source (this
environment's installed `transformers/models/gemma3/`, and the actual
`modeling_internvl_chat.py` downloaded from OpenGVLab/InternVL3-2B's HF
repo) rather than guessed from memory, and are structurally tested against
fake models -- but **neither has been run against real weights**: this
environment has no GPU, and `google/gemma-3-4b-it` is a **gated** HF repo
(you need `HF_TOKEN` set, with access granted at its model page, before
`Gemma3Adapter.load()` will work). **Run `--verify` for every new model
before trusting ANY intervention result from it** -- this project's own
history (three failed `--verify` rounds for Qwen's `get_image_features`
path, looking fine by every superficial check for two of them) is exactly
why that's not optional, and there's no reason a different model's adapter
would be immune to the same class of bug on the first untested attempt.
`InternVLAdapter` also doesn't support `get_image_features`-style vision
interception at all (InternVL's analogous method is `extract_feature`,
not intercepted) -- it only uses `layer0_embed`, which is this project's
own trusted default for every model anyway.

**`--model_id` / `--adapter`** were added to `eval_behavior.py`,
`describe_check.py`, `text_only_check.py`, `probe.py`, and `intervene.py`.
`--adapter` is only needed to force a specific adapter for a `--model_id`
`get_adapter` doesn't recognize by substring match (it falls back to
`QwenVLAdapter` with a warning rather than guessing at a different
architecture's conventions). Each script writes its output to
`<model_short_name>/` beneath its OWN existing base directory (see the
directory listing above) via `adapters.output_dir_for`, so results from
different models never collide.

**Relative-depth layer arguments.** `--layers` (`intervene.py`),
`--steer_layers`, and `--verify_layers` accept `rel:f1,f2,...` (floats in
`[0,1]`) in addition to absolute indices, resolved to each model's actual
layer count once it's loaded (`resolve_layers_cli` /
`adapters.resolve_layers_arg`) -- so the SAME `--layers rel:0.4,0.5,0.6,0.7`
sweeps "the same relative window" on a 28-layer and a 36-layer model,
rather than the same absolute numbers landing at very different fractions
of each model's depth. Every Experiment A/B output row also saves
`num_layers` and `relative_depth` alongside the absolute `layer`, so a
readout window found on one model can be compared to another's by
POSITION IN THE STACK (see `compare_models.py` below). `--layers
readout_window` is kept as a literal absolute-layer shorthand for THIS
project's own Qwen-3B finding (layers 14-26), not reinterpreted as
relative.

**`run_model.sh`** runs the full pipeline for ONE model in order: behavior
check, describe check, text-only check, probe extraction + probing,
`--verify`, and Experiment A (with the transfer-to-baseline + per-layer
analysis). Assumes `data/`, `data_balanced/`, `data_positions/` already
exist (clock images don't depend on which VLM is being tested, so this
doesn't regenerate them per model). Kaggle-friendly: `!bash run_model.sh
<model_id> [adapter_name]` from a notebook cell works the same as from a
shell. Pass `--smoke` to cap every stage to a handful of images/pairs --
**always run this first on a new adapter** before committing to the full
sweep, for the same reason `--verify` isn't optional (see Trust levels
above):
```
./run_model.sh OpenGVLab/InternVL3-2B internvl3-2b --smoke   # a few minutes, sanity check first
./run_model.sh OpenGVLab/InternVL3-2B internvl3-2b           # the real run, once --smoke + --verify look right
```

**`compare_models.py`** builds one table across every model with results
under `results/` (minute/hour/exact accuracy from `eval_behavior.py`;
self-consistency -- does the model's STATED description agree with its OWN
stated final answer, independent of correctness -- from `describe_check.py`;
text-only hand-to-time accuracy from `text_only_check.py`; best-layer and
final-layer `hidden_meanpool`/minute probe R² from `probe.py`) plus ONE
figure overlaying every model's Experiment A readout curve (image-token
`to_B` transfer rate) against RELATIVE depth, so models with different
layer counts are genuinely comparable on one axis. Every source file is
optional -- a model missing a step still gets a row with `NaN` for what's
missing, plus a printed note saying exactly what to run, rather than
crashing the whole comparison:
```
python compare_models.py                                    # every model with results/ under it
python compare_models.py --models qwen2.5-vl-3b,gemma-3-4b-it
```

## Notes for Kaggle's T4 (16GB)

- `float16` keeps the ~3B parameter model comfortably under the 16GB budget
  (roughly 6-7GB for weights, plus activations).
- The eval and probe-extraction scripts both process one image at a time (not
  batched) to keep the code simple and easy to read/debug -- a deliberate
  simplicity trade-off, not a perf-critical pipeline.
- If you hit a CUDA OOM anyway, lower `image_size` in `clocks.py` (default
  512x512) or reduce `max_new_tokens` in `eval_behavior.py` / `probe.py`
  (default 16, already small since the answer is just `HH:MM`).
- `probe.py --stage extract` does roughly 2x the per-image GPU work of
  `eval_behavior.py` (one plain forward pass to capture hidden states, plus
  one `generate()` call to score the answer, each of which separately
  re-runs the vision encoder) -- expect it to take longer than Step 1's eval
  run for the same image count. Use `--max_images 8` first to sanity-check
  the whole pipeline (including the probing stage) before committing to the
  full 480-image run.
- `probe.py --stage probe` reduces activations to `--n_components` (default
  100) dimensions with PCA before fitting each linear probe -- both to keep
  cross-validated Ridge/LogisticRegression fits fast at ~2000+ raw hidden
  dimensions with only ~480 images, and to reduce overfitting risk from
  fitting a linear model with more features than samples.
- `intervene.py` caches each source image's FULL per-position, per-layer
  hidden states (not just the pooled vectors `probe.py` keeps) so it can
  patch any layer/position combination -- roughly 150-250MB per cached
  image, held only transiently (per pair/trial image, not accumulated
  across the whole run), well inside a T4's RAM. Compute-wise, Experiment
  A's default settings (`--n_pairs 5`, every layer, all 3 position sets,
  3 conditions) run on the order of ~1500-1700 `generate()` calls; each is
  small (`--max_new_tokens 16`) but the hook adds a little overhead per
  call, so expect it to take longer than a single `eval_behavior.py` pass
  over the same image count -- the printed time estimate (measured from the
  first few trials, not guessed) tells you the real number before it
  commits to the full sweep. `--max_pairs 1 --layers 0,1,21,36` finishes in
  a couple of minutes and is worth running first to confirm the hooks work
  correctly against the real model (they're tested locally against a fake
  decoder stack, but transformers-version quirks -- like the vision
  hook's bare-tensor/tuple/ModelOutput ambiguity that already bit this
  project once -- can only be confirmed against the real thing).
