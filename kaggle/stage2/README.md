# DraftFree Stage 2

[Read the results and the status of the follow-up experiments](RESULTS.md). The public checkout contains the source and [frozen settings](protocol.json). For a new local setup, copy those settings to `results/draftfree/2026-12-18/protocol.json` before loading the adapted checkpoint. The private run directories, original pilot notebook, data and trained weights must be supplied separately.

This experiment asks whether an opening alone can support a readable three-sentence continuation. Every primary sample starts with two English sentences and a random seed. There is no supplied ending, target length, retrieved story or autoregressive text generator.

**What “draft-free” means here.** The prior repeatedly predicts soft word distributions. Most of the mass can concentrate on one vocabulary item. The model therefore constructs a detailed internal plan in word-embedding space. It needs multiple bidirectional passes and, for ranked output, multiple candidates. A Gaussian-to-text model in a single pass remains a separate research question.

## Run in Colab

The current workflow uses a Mac as an editor and sends generation to a hosted Colab CPU. Start with the [private notebook or terminal instructions](colab/README.md). The [token detector](detector/README.md) was trained separately in a private Kaggle T4 session. The notebook offers the original selector, an optional revision of internal states, a search over extra last sentences and a [shared prior](diffusion/README.md). It never needs an example ending. The checkpoint files are separate from the source. See the [19 December findings and stopping point](RESULTS.md#19-december-2026--follow-up).

## Historical local demo

The launchers below run the model on the computer that opens them. Use the Colab workflow above to keep the editor free of model inference.

The Mac launcher in `results/draftfree/2026-12-18/Try DraftFree.command` starts the offline demo in the existing Python environment. Type a short opening, use `/again` for new noise, or `/quit` to finish. The context window allows 30 WordPiece tokens before the special tokens. The terminal shows the seed and the selected draw.

For a paired comparison, type `/compare`, then enter an opening. Type `/draws 4` and `/repeat` to use the same opening and seed with fewer candidates. Use `/seed 42` to set the next seed, `/seed random` to restore randomness, and `/settings` to check the active configuration. Type `/help` for all controls. The interactive demo does not store a history file.

From the project root in the prepared ML environment, run

```sh
python kaggle/stage2/demo.py "The school bus was late. Liam was worried about his exam." --seed 42 --compare
python kaggle/stage2/demo.py "Mia loved to cook. Her oven suddenly broke." --seed 73 --draws 1 --json
python kaggle/stage2/demo.py "Nora found a lost dog. She called the number on its tag." --seed 21 --text-choice
python kaggle/stage2/demo.py "Nora found a lost dog. She called the number on its tag." --seed 21 --shortlist-only
```

The optional `--text-choice` switch costs additional memory and time. It requires the cached Skywork weights and at least eight candidates. It scores every finished ending. With more than eight draws, it also reports the choice restricted to the eight highest combined-reader scores. The standard offline demo does not load Skywork.

On this Mac, `Try DraftFree with Scorer.command` uses `--shortlist-only`. It runs the same generation and primary ranking, then sends just eight finalists to the local Skywork classifier. Both choices are printed. The eight are chosen by the combined reader, which can disagree with the primary ranking. This shortcut can miss the highest text score outside the shortlist. With `--json`, look for `ending`, `shortlist_choice` and `text_scored`. Only full text scoring adds `text_choice`. The extra timing includes classifier inference. All times exclude initial model loading.

After any opening, type `/choices` to inspect up to five existing results in primary rank order. Use `/choices 32` to see the entire pool. The numbered draws are stable for that run. From a shell, `--top 5 --json` includes up to five ranked candidates with the same primary winner. Scores are relative to this pool and have no probability interpretation. The optional local CPU classifier uses a memory-mapped safetensors checkpoint, selects only the embedding rows in use and converts each linear map to float32 when needed.

The default reads the frozen configuration from `results/draftfree/2026-12-18/protocol.json`. The first draw is a low-cost control. Setting `--weight 0` removes the decoder adjustment. The lower-level `sample.py` also supports the original Gaussian and learned Gaussian models with `--model gaussian` and `--model conditional`. The tools never train on the Mac. CPU float32 and Kaggle mixed precision can produce different decisions at close margins, even with identical initial random numbers.

## What happens inside the model

1. The prior predicts three sentence lengths from the opening. Sampling keeps 5–14 word pieces per sentence and 20–31 overall. One suffix slot is reserved for the ending marker.
2. A separately trained [BERT masked language model](https://huggingface.co/google-bert/bert-base-uncased) predicts distributions across all open positions. A continuous, noise-perturbed mixture of embedding vectors occupies each accepted position. Other positions remain uncertain. There is no left-to-right word loop.
3. Frozen Stage 1 maps the soft suffix to 768-dimensional latents. A separate prompt encoding never sees the suffix. The original FlowNet predicts a covector and MetricNet predicts a positive diagonal metric. Two Euler steps use the elementwise quotient of these predictions as velocity.
4. The frozen parallel decoder reads all positions together. An optional, confidence-weighted cosine score from the original soft states can protect details such as uncommon names. Its weight is fixed before confirmation.
5. The primary selector scores continuous vocabulary distributions. A learned coherence classifier, [ELECTRA](https://huggingface.co/google/electra-base-discriminator), repetition checks and a human-versus-generated reader have separate ablations. They can choose an existing candidate. No selected ending is passed back to a generator.
6. The secondary comparison gives [Skywork Reward V2](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-1.7B) complete endings. This larger classifier uses causal attention and returns one scalar per text. It never proposes or changes a word. The first development study used the eight highest combined-reader candidates. Confirmation compares that shortlist with the full pool.

The event study updates three regions of the sequence with different delays. The `together` setting starts all three sentences at once. `open`, `overlap` and `cool` delay each subsequent sentence by two, four and five rounds respectively. `blocks` runs the three sentences sequentially with parallel updates inside each. All schedules use 18 rounds, with no left-to-right word sampling. The new prior adapts the earlier masked model to partial and full clause masks. Its vocabulary, length head, Stage 1 and metric flow stay fixed. The extra `clarity` rule adds the expected log probability of the soft proposal under the unadjusted top-48 distribution and penalizes repeated pairs.

The locked setting uses `together`, `joint`, 32 draws, temperature from 0.82 to 0.60, a sentence cap of 11, support weight 14 and zero delay. Its length head first samples a layout totaling 20–31 pieces, then clips individual lengths to the schedule cap. Some possible layouts become shorter after clipping. The development seed is 8671 and the confirmation seed is 87219. Candidate j on opening i uses seed `(87219 + 100003*i + 1009*j) % (2**63 - 1)`, with both indices starting at zero. The demo runs a single opening, so a stored story number s uses `--seed 87219+100003*(s-1)` after evaluating that expression.

The archived protocol was written once by `freeze.py` before submitting the confirmation notebook. Its SHA-256 is `fa4f3da16ea5e3eb4e0a0e91161db4b0235b0bfa8fbed6012eb417c3a481384d`. The primary selector combines learned coherence, ELECTRA and structural checks. The extra `masked` rule asks the frozen BERT prediction head to assess soft context in five separate groups of positions. No target ending is supplied. Optional readers and alternate readouts are for diagnosis.

The starting point is [Zhang’s technical report](https://arxiv.org/abs/2605.15557) and the corresponding [public DraftPrior checkpoints](https://huggingface.co/lifatsastain/structured-latent-text-refinement/tree/main). Relevant context includes [Soft-Masked Diffusion Language Models](https://arxiv.org/abs/2510.17206), [continuous decoding for masked diffusion](https://arxiv.org/abs/2606.29066) and [ELECTRA](https://arxiv.org/abs/2003.10555). This experiment uses its own training and inference procedures.

## Reproduce the runs

The notebook files capture the submitted versions of the code, including the frozen architectural definitions. Each folder contains a notebook and private Kaggle metadata. Their outputs are kept under the same folder names in the dated results directory. All notebooks that use Stage 1 read the private `lifatsas/rocstories-stage1-768-decoder` input.

| Folder | Purpose | Inputs beyond Stage 1 |
| --- | --- | --- |
| `conditional` | Matched conditional Gaussian experiment | Original 16,000 training examples |
| `embedding` | Soft embedding prior and local metric flow | Expanded training partition |
| `judge` | Coherence classifier trained on synthetic disruptions | Training stories only, no Stage 1 |
| `study` | Five sampling settings on the development set | Embedding and judge checkpoints |
| `context` | Four schedules for reconsidering uncertain positions | Embedding and judge checkpoints |
| `readout` | Compare decoder scores on identical candidate states | Embedding and judge checkpoints |
| `reader` | Same-prompt human and generated training pairs | Embedding and judge checkpoints |
| `selection` | Compare selectors and candidate counts | Embedding, judge and reader checkpoints |
| `events` | Compare five schedules and an unadapted control | Embedding, judge and reader checkpoints |
| `confirmation` | One frozen configuration on the reserved set | Same three checkpoints and the event prior if selected |

The original Gaussian pilot remains in `kaggle/DraftFree.ipynb`. New builds use its embedded protected modules. Run the builder scripts only for new experiments. The archived notebook cells are authoritative for past runs. The repository’s tracked source, original notebook and old experiments can stay in place.

An adapted run additionally needs `events/output/events.pt`. The demo checks the parent identifiers before loading those weights. Use `--original-prior` with the same seed to disable the extra mask adaptation.

Keep local model files in the existing layout. The Stage 1 checkpoint is at `../model/stage1_rocstories_768_best.pt` relative to the repository. Place downloaded `continuous.pt`, `judge.pt` and `reader.pt` in the corresponding `embedding/output`, `judge/output` and `reader/output` directories beneath the dated results directory. Pretrained checkpoints are pinned by revision in the source. The demo uses local caches only. The code archive omits large weights, credentials, Hugging Face caches and private generated stories.

## Evaluation

The [ROCStories snapshot](https://huggingface.co/datasets/mintujupally/ROCStories/tree/db6629716bd11c0d45bcb2fddc1b4bd6c35d8faa) is shuffled with seed 1337. The first 128 eligible test examples reproduce the pilot. The next 128 are development cases. The following 512 are reserved for the frozen comparison. Training excludes matching test prompts, including tokenized collisions. This separation covers the experiments here. The data seen during pretraining by public checkpoints cannot be ruled out.

The evaluation entry points assume the private outputs have already been downloaded into their folders. They do not launch a session.

```sh
export HF_HUB_OFFLINE=1
python kaggle/stage2/test_protocol.py
python kaggle/stage2/study_eval.py pilot
python kaggle/stage2/study_eval.py dev
python kaggle/stage2/study_eval.py context
python kaggle/stage2/compare_outputs.py readout
python kaggle/stage2/compare_outputs.py selection
python kaggle/stage2/compare_outputs.py events
python kaggle/stage2/compare_outputs.py confirmation
python kaggle/stage2/receipts.py
```

- `held_out.py` rebuilds the two prompt-only Gaussian controls with paired noise. `diagnose_draft.py` builds the answer-assisted controls separately. The optional 64-slot Stage 1 file must match the 64-slot public priors.
- `evaluate.py` uses [GPT-2](https://huggingface.co/openai-community/gpt2) for suffix likelihood and [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) for prompt similarity. Neither supplies words or ranks individual candidates. Scores refer to lowercase text with normalized apostrophes.
- `audit.py` scans eligible training stories for eight-word matches. The generator has no such index. A match can be a common expression. A missing match cannot rule out all memorization.
- `distribution.py` uses [MAUVE](https://github.com/krishnap25/mauve) on [GPT-2 Large](https://huggingface.co/openai-community/gpt2-large) final-token features and the repository’s lexical metrics. Repeated clustering seeds measure sensitivity to quantization. Short samples make those estimates noisy.
- `details.py` uses a [person-name tagger](https://huggingface.co/dslim/bert-base-NER) on original openings and a literal numeral check. It measures preservation of details already present in the diagnostic projection. It misses some names and cannot verify reasoning.
- `blind_review.py` prepares a fixed, label-hidden AI review. The interactive HTML stores the user’s own ratings separately. Neither review trains a model.

## Check the frozen comparison

Use Python 3.11 or later. The private Kaggle outputs go in `results/draftfree/2026-12-18/<folder>/output`. The matching downloaded notebook and its remote metadata go in the sibling `remote` directory. `receipts.py` checks those copies and sums the elapsed times of the individual sessions. It excludes the December 15 pilot. The reported times are execution logs. Kaggle may account for quota differently.

Set `R=results/draftfree/2026-12-18` from the project root. The following commands use existing checkpoints and cached public models. The 64-slot assisted run requires the corresponding Stage 1 checkpoint.

```sh
export HF_HUB_OFFLINE=1
R=results/draftfree/2026-12-18
python kaggle/stage2/held_out.py --split confirm
python kaggle/stage2/diagnose_draft.py --source "$R/confirm/local-gaussian-conditional.json" --output "$R/confirm/assisted" --stage1-64 /path/to/stage1_rocstories_768_64x64_best.pt
python kaggle/stage2/compare_outputs.py confirmation
python kaggle/stage2/details.py "$R/confirmation/output/confirm-final.json" --out "$R/final-scores" --labels unadjusted_prior no_support no_flow selected
python kaggle/stage2/distribution.py "$R/final-scores" --keys selected single verified draft_3 draft_5 gaussian conditional reference
python kaggle/stage2/budget_curve.py
python kaggle/stage2/diagnostics.py
python kaggle/stage2/final_view.py
```

The controls under `confirm/assisted` receive corrupted or full reference text. Keep these files separate from the prompt-only generators. The three percent and five percent settings control deletion of eligible pieces. Punctuation, numbers and some long pieces are protected. The results are new deterministic comparisons using prior checkpoints.

The main evaluation writes `final-scores/metrics.csv`, `scores.json`, `review.csv` and `review.json`. The terminal classifier is labeled `verified` in the raw files. This name records a selection rule. It gives no guarantee of correctness. The fixed-candidate decoder and flow checks keep the original winner even when the score would change. The nearest-vector check is diagnostic only.

The two `rerank_` controls recompute the primary score on all 32 candidates with either flow or support removed, then choose a new winner. In contrast, `no_flow` and `no_support` keep the original winner. Counts in `diagnostics.json` distinguish a change in the winner, a change in the final text and a change in an active word piece. `budget_curve.py` calculates expectations over uniformly sampled subsets of the same 32 candidates, sharing probability across ties. The single-draw result in the viewer is the actual first draw. Bootstrap intervals treat each opening and all its candidates as one unit.

Open `DraftFree.html` from the results directory in a browser. Quick comparisons show the single draw, original Gaussian start, answer-assisted draft, terminal ranking, metric flow and decoder adjustment. A direct link fragment such as `#story=7&b=no_flow` chooses a story and comparison. Blind review hides the candidate pool and shuffles the pair. The viewer never sends a prompt or vote to a server. Export your ratings before closing if browser storage is unavailable.

- `screen.py` creates the small development screens and a disjoint secondary screen. These AI assessments remain separate from browser votes.
- `blind_review.py prepare` creates the masked main packet. After grading, `blind_review.py unmask` joins the grades with the assignments. The CSV columns are `number,A,B,C,note`. The rubric is saved with the packet. This step cannot supply independent human judgments.
- `pool_read.py prepare` shuffles all 32 candidates for each of 12 other openings. Inspect the cases with `pool_read.py show --start 1 --count 2`. The `ai-pool/grades.csv` columns are `number,grades,note`, with 32 digits per item and optional spaces. Run `pool_read.py unmask` to compare opportunity with the actual selections. This tiny panel measures how often a better choice was available in these pools.
- `matched.py infer` runs the archived 32-slot checkpoint at `../model/stage2_conditional_flow_decoder_joint_best_rocstories_768.pt` with the earlier 5% draft and visible padding mask. It uses the joint encoder, decoder, metric flow with 16 Euler steps, checkpoint scale 0.01, fused head weight 0.1 and fixed-length argmax. Padding is reset after each step. There is no global recalibration. This diagnostic differs from the historical benchmark. Run `study_eval.py matched` for the separate automatic scores. `matched.py prepare` creates a label-hidden packet of 96 previously ungraded prompts drawn from the cases where the opening and full answer fit. Supply `matched/grades.csv` with columns `number,A,B,C,D,note`, then run `matched.py score`. Its seed and eligibility rules are separate from the locked readings.
- `counterfactual.py infer` generates the authored paired prompts after configuration lock. `counterfactual.py show` displays them with the ending order hidden. For each pair, record which opening better fits the first ending in `counterfactual/matches.csv` with columns `number,choice,note`. Use A, B or ? and run `counterfactual.py score`. An ambiguous match does not imply the story is badly written.
- `archive.py --check /path/to/DraftFree-source.zip` verifies the packaged files and SHA-256 manifest with the standard library. Building an archive also verifies the locked hashes against the full local research workspace.
- `mechanism_read.py plan` reserves the remaining 276 openings once the three locked samples and the length-matched supplement are excluded. `mechanism_read.py prepare` makes the shuffled packet of differing texts and `mechanism_read.py score` reads `ai-mechanism/grades.csv` with columns `number,grades`. Each string of digits gives one grade per distinct ending. Identical normalized text always ties. This exploratory comparison estimates paired differences only. The Method tab links to changed cases.

After the readings, rerun `diagnostics.py` and `final_view.py`. The Pairs tab uses the saved same-seed cases. A fragment such as `#pair=7` opens one of those pairs. The full candidate pools, diagnostic filters and independent readings are available under Stories and Scores. All displayed samples are original predictions. The local viewer needs no server.

The optional AI grade panel appears on individually rated cases. For the twelve fully graded pools, choose “AI grades · best first” inside the pool to see the highest-rated available alternatives. A separate vote is required to save your own preference. Blind mode hides those controls and clears any grade-specific filter.

## Additional short-context test

The separate `fresh` study was planned after seeing the main results. It asks if discounting overused wording improves the confidence selector. It uses 96 more short-context openings after the original 768. It rejects tokenized matches to training or any earlier split. The human ending determines evaluation eligibility only. The inference jobs that generate and rank the original candidates read only a list of openings, the fixed settings and model assets.

`phrase_costs.txt` records the frequencies as 570 numeric costs. The source pools contain 4,096 generated development endings. For lengths one through three, a sequence must occur in at least 20 generated endings from at least eight different openings. Its rate of occurrence is divided by the training reference rate after adding 20 successes and 20 trials to the latter. The cost grows logarithmically from zero at twice the rate to one at eight times the rate. Each position pays the largest of the three expected costs, using the top four soft word probabilities without renormalizing. The total is multiplied by 0.48 and subtracted from the existing `clarity` score. A generated text is never fed back to the prior. This follow-up has no gradient updates.

The main contrast is `specific` versus `clarity` on identical candidates. The other three arms are the original selector, the separate Skywork classifier on the top eight by `blend`, and the earlier joint model supplied with a corrupted answer. All five were specified in `fresh/design.json`. The first opening replays the original sampler to check all 32 texts and ranking vectors. The separate classifier evaluates only the eight eligible texts on CPU. Small numerical differences from GPU results are possible.

```sh
export HF_HUB_OFFLINE=1
python kaggle/stage2/phrase_cost.py
python kaggle/stage2/fresh.py plan
python kaggle/stage2/fresh.py assisted
python kaggle/stage2/fresh.py infer
python kaggle/stage2/fresh.py verify
python kaggle/stage2/fresh.py prepare
python kaggle/stage2/fresh_view.py evaluate
```

Read the shuffled `fresh/masked.json` packet without looking at the scores. Record the grades in `fresh/grades.csv`, with fields `number,grades` and one digit for each distinct option in presentation order. Identical normalized strings share a single grade. Run `python kaggle/stage2/fresh.py score` and `python kaggle/stage2/fresh_view.py build` to create the supplementary report and offline `Follow-up.html`. The two viewers use separate rating identifiers. No follow-up result changes the main comparison.
