# DraftFree Stage 2 results

**18 December 2026 · ROCStories · 512 held-out openings**

The model produced readable three-sentence continuations using only the opening and random noise. It still fell short of the quality of the draft-assisted controls. No independent human evaluation was conducted.

The primary system predicts lengths and updates soft word mixtures across three sentences over 18 bidirectional rounds. Frozen Stage 1 and two metric-flow steps precede parallel decoding. The primary selector chooses among 32 candidates before final word selection. The separate text classifier scores completed candidates without editing them. The internal word mixtures become nearly discrete. This is a multi-pass generator.

## Reading results

One AI reader saw the methods in shuffled order without labels. A plausible ending can be generic or slightly awkward. The stricter natural grade also requires clear progression and consistent details.

| Reading group | Method | Plausible | Natural |
| --- | --- | ---: | ---: |
| Primary | First draw | 16 / 64 | 1 |
| Primary | Selected from 32 | 22 / 64 | 2 |
| Primary | Assisted 64-slot prior, 3% deletion | 42 / 64 | 12 |
| Secondary | Selected from 32 | 29 / 64 | 2 |
| Secondary | Text classifier on eight finalists | 36 / 64 | 2 |
| Secondary | Text classifier on 32 | 36 / 64 | 2 |
| Short context | Selected from 32 | 40 / 96 | 2 |
| Short context | Text classifier on 32 | 45 / 96 | 2 |
| Short context | Assisted 32-slot joint model, 5% deletion | 59 / 96 | 25 |
| Short context | Assisted 64-slot prior, 3% deletion | 71 / 96 | 30 |

Each group used different openings. Within the primary group the prompt-only plausible rate trailed the assisted rate by 31.3 percentage points. The paired 95% bootstrap interval was 14.1 to 46.9 points lower. The two assisted models receive most of the human answer. These are deterministic controls using earlier checkpoints. They differ from the [original paper’s evaluation](https://arxiv.org/abs/2605.15557).

## What changed

- On 512 stories, all 512 primary outputs had three punctuation groups and a final stop. Repeated four-word phrases fell from 79 first draws to zero selected endings. Repeated word pairs remained in 239 endings.
- Every one of 12 further pools contained a plausible option. The primary selector found one in four pools and the separate classifier found one in seven. Only two pools contained a natural ending.
- Removing both metric steps changed five of 512 texts at the same selected draw and six after repeating selection. The gain over the original Gaussian pilot also involved a new prior, more data and more training. These observations give little evidence of a large contribution from the flow at this setting.
- On 16 authored same-seed pairs, the AI reader matched four ranked pairs to their openings, reversed two, and found ten ambiguous. The model often preserved the topic while ignoring a changed fact.

## Snapshot on 18 December

The ten private Kaggle run logs totaled 9,487 seconds, counting overlapping sessions separately. The original pilot predates this total. Recorded runtimes may differ from quota accounting. The original [configuration](protocol.json) was frozen before confirmation.

A separate 96-opening phrase-discount follow-up stopped after 57 generations and 56 classifier evaluations. No aggregate conclusion is reported for it. The subsequent all-candidate fact replay was canceled before launch. The source includes those unfinished follow-ups for reproducibility.

The public source excludes private notebooks, checkpoints, raw stories, grades and local viewer data. The submitted notebooks and Mac launchers in the [research guide](README.md) refer to the private workspace. The notebook builders use the original locally prepared pilot as a dependency.

## 19 December 2026 · Follow-up

**The prompt-only model still trails the draft-assisted model in natural writing.** On the completed set of 96 new openings the original selector came within one plausible ending of the assisted control, but received zero natural grades against 14. One AI reader graded the shuffled, deduplicated options. The comparison cannot establish parity.

The [new detector](detector/README.md) trained in a private Kaggle T4 session. A [hosted Colab CPU](colab/README.md) ran the new model comparisons. Training left the event prior, frozen Stage 1, FlowNet and MetricNet unchanged. The initial 512-story results above are preserved.

### Can the new detector improve selection among finished stories?

The trial reused the 32 candidates from 83 shorter archived stories. The new mixture combined the original joint score, Skywork and a token error detector. The main comparison was the mixture with the trained detector against Skywork alone. Each distinct ending was graded once per opening with method names hidden.

| Selector | Plausible out of 83 | Natural out of 83 | Plausible on 56 first readings |
| --- | ---: | ---: | ---: |
| Original | 23 | 2 | 18 |
| Original plus trained detector | 32 | 4 | 24 |
| Skywork | 38 | 3 | 27 |
| Combined with frozen detector | 40 | 3 | 26 |
| Combined with trained detector | 39 | 3 | 25 |
| Assisted joint model, 5% deletion | 48 | 24 | 32 |

The trained mixture changed 37 of Skywork’s choices. It alone produced a plausible ending on eight openings and Skywork alone did so on seven. That is a gain of **1.2 percentage points**, with a paired 95% bootstrap interval from −8.4 to +10.8. The sample gives no clear evidence of improvement. Substituting the trained detector for the frozen one also yielded one fewer plausible ending.

The 83 openings excluded four previous reading panels. Before grading we identified 27 that appeared in a fifth panel about the flow. The final column repeats the comparison on the 56 openings absent from all five. These are subsets of the original archive.

Across the 226 distinct choices returned by the five prompt-only selectors, 55 openings had a plausible option and only five had a natural one. This is a retrospective upper bound for those displayed choices. It excludes candidates that none of the five methods selected. The assisted system received most of the human answer.

An exploratory reanalysis gave the same extra weight of 0.90 to the frozen detector. The original selector produced 23 plausible endings, the extra frozen term 30 and the trained term 32. The trained variant alone succeeded on four openings and the frozen variant alone on two. The 2.4-point difference has a paired 95% interval from −3.6 to +8.4. Much of the higher count was also available without training. These results reuse the same 83 openings.

The new detector trained for 3,200 updates, with no skipped updates. On 205 synthetic development corruptions the highest-scoring position was a changed token 126 times with adaptation and 125 without it. The detector preferred the clean example 174 times against 171 before adaptation. The corruption task is distinct from story generation.

### Independent 96-opening follow-up

The interrupted phrase-discount study is complete. Its openings came after the original 768 pilot, development and confirmation stories. The evaluation kept only short contexts that fit the draft-assisted model. Only the opening and random seed entered prompt-only generation. The first saved opening replayed on Colab with identical text on all 32 draws and all four selections. The first 57 masked rows also matched the final packet. The AI reader graded 348 distinct choices across all 96 openings.

| Method | Plausible | Natural | Contains “happy” | Repeated word pair |
| --- | ---: | ---: | ---: | ---: |
| Original selector | 38 | 0 | 17 | 46 |
| Confidence selector | 37 | 2 | 17 | 24 |
| Confidence with phrase discount | 30 | 2 | 4 | 29 |
| Skywork on eight finalists | 37 | 2 | 11 | 41 |
| Assisted joint model, 5% deletion | 39 | 14 | 2 | 20 |

The planned comparison changed 49 selections. The phrase penalty produced a plausible ending on six openings where the unpenalized confidence selector failed and lost thirteen in the other direction. The difference was −7.3 percentage points, paired 95% interval −15.6 to +1.0. Despite fewer uses of “happy,” the evidence does not support enabling the discount.

The original prompt-only selector came within one plausible ending of the assisted control. For plausibility the paired 95% interval spans −14.6 to +12.5 points, too wide to establish equivalence. For the stricter natural grade, prompt-only trailed by 14.6 points, with a paired interval of −21.9 to −8.3. Only two openings had a natural option among the 252 distinct prompt-only choices shown. These counts use a single AI reader and do not cover every candidate in each pool.

### New generator and stopping point

The [experimental shared prior](diffusion/README.md) combines the event model and a [block diffusion model](https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1) before decoding. It uses the opening and random noise. In a development run on three hand-written openings, changing sentence priority and penalizing repeated spans reduced four-word copies from the opening from six of twelve endings to one of twelve. Some endings still contradicted the opening. Those examples were used in tuning and do not measure generalization.

The next 96-opening study stopped after **25 of 96** cases. These include the baseline, detector and soft revision on the same 32 draws. The separate 64-slot control completed all 96 openings after reproducing 16 historical results. No grades were assigned on this set. The frozen-weight control, extra last sentences, full eight-draw comparison and all-candidate fact replay did not run on the evaluation set. There is no quality result for those experiments. The original selector remains the benchmark.

The source here excludes private checkpoints, case records and grades. The [Colab guide](colab/README.md) describes resuming the study with its original private files. Exact replay checks also require the recorded historical source versions.

### Compute

The eleven private Kaggle sessions in this series logged 10,269.718 seconds in total, about 2 h 51 min 10 s of the three-hour allowance. The older pilot remains separate. The service’s quota accounting can differ from log duration.
