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

## Snapshot at stop

The ten private Kaggle run logs totaled 9,487 seconds, counting overlapping sessions separately. The original pilot predates this total. Recorded runtimes may differ from quota accounting. The original [configuration](protocol.json) was frozen before confirmation.

A separate 96-opening phrase-discount follow-up stopped after 57 generations and 56 classifier evaluations. No aggregate conclusion is reported for it. The subsequent all-candidate fact replay was canceled before launch. The source includes those unfinished follow-ups for reproducibility.

The public source excludes private notebooks, checkpoints, raw stories, grades and local viewer data. The submitted notebooks and Mac launchers in the [research guide](README.md) refer to the private workspace. The notebook builders use the original locally prepared pilot as a dependency.
