# Testing a token detector without a supplied draft

The research question is whether the system can make a better continuation using only the opening and noise. A classroom-style corruption test measures whether a model recognizes an altered word. The separate story readings measure whether that skill helps the story.

[Run the model in Colab](../colab/README.md) · [Earlier results](../RESULTS.md)

## What changed

A rank-8 update modifies the query and value projections in 12 ELECTRA layers. All 294,912 learned parameters sit in these low-rank updates. The original ELECTRA classifier remains available. The language prior, word embeddings, length head, frozen Stage 1, decoder and metric flow are unchanged.

The training code takes real endings from the training partition, masks some interior words and draws replacements from the frozen event prior. On some examples the prior sees only part of the opening. The detector compares the intact and modified endings against the full opening. A replacement that reproduces the same token is labeled unchanged. The loss combines per-position detection with a preference for the intact story. No reading grades enter training.

### Private Kaggle run

The version 1 notebook completed 3,200 T4 updates on 76,908 eligible training stories with batches of 32. Its sole private model input was the original DraftFree Events notebook. The base BERT tokenizer and ELECTRA discriminator are pinned by revision. The final finite checkpoint was selected by the preset step and time budget. Intermediate validation scores did not choose the model.

| Development check | Frozen | Trained |
| --- | ---: | ---: |
| Located a changed token with the top suspicion score | 125/205 | 126/205 |
| Preferred the intact story | 171/205 | 174/205 |
| Mean token log loss, lower is better | 0.1933 | 0.1769 |
| Clean token false positives | 0.490% | 0.465% |

The two corruption conditions reuse the same 128 development stories. Of 256 attempts, 205 altered at least one token. A plausible substitution can still count as a change. These results alone do not establish a story-quality gain.

## Two different decisions

**Before decoding.** `revision.py` works on continuous states. On the same 32 prompt-only draws it compares the original selector, ranking with the new detector, and one optional parallel revision. A candidate can revisit at most two nonadjacent interior positions whose detector probability reaches 0.25. It masks the suspect positions together, proposes new soft states and applies the same frozen Stage 1, metric steps and readout. The proposal must preserve the original score and improve the detector-adjusted score by at least 0.15. No decoded text enters the loop. A two-position intervention can affect more than two words through the contextual decoder.

The evaluation in `study.py` takes the first 96 eligible short openings after all previously reserved indices through 973, counting from zero. It excludes duplicate tokenized prompts, including collisions with training. The opening length limit is 30 word pieces. The human ending must fit 31 word pieces for comparability. Ending length only affects evaluation eligibility. A separate file containing the human ending is opened after generation. The primary comparison is the difference in plausible rates between revision and the original selector.

**After decoding.** `archive_screen.py` reads complete archived texts. It can only select one of 32 existing candidates. The combined score is the within-pool standardized Skywork score plus 0.45 times the standardized original score and 0.60 times the standardized negative ELECTRA penalty. The frozen and adapted versions use exactly these same weights. The separate detector-only addition gives the standardized detector signal weight 0.90 relative to the original standardized score. This completed-text experiment does not implement the soft revision.

All 83 short openings outside the first four reading panels are included. Another mechanism-specific analysis had already graded some outputs for 27 of those openings. The correction and list of 56 openings outside all five panels were saved separately before the new reading. The original 83-case comparison remains intact. The primary comparison is trained combination versus Skywork alone.

In both readings a single AI reader sees deduplicated endings in random order without method labels. A score of 2 or 3 counts as plausible. A 3 also requires natural wording and clear progression. Uncertainty uses paired resampling by opening. Each two-sided exact test uses discordant binary outcomes. Secondary contrasts are exploratory.

### More than a word change

The separate `branches.py` experiment ranks the original 32 soft states with the detector. For each of the four highest scores it keeps the first two predicted sentence regions and replaces the last region with masks and a terminal period. The length head proposes three lengths using the 18th, 50th and 82nd percentiles of the allowed last-sentence distribution. The maximum length is eleven slots and each complete ending must leave room for a separator. Six rounds fill open positions in parallel.

The same frozen encoder, two natural-velocity steps, decoder and ranking rule evaluate all twelve proposals. The highest score among all 44 wins. Ties keep the earlier candidate. The soft inputs for the first two sentences are preserved. The contextual decoder can still change some words there.

The secondary comparison uses the same 96 openings as the original revision. It asks whether the extra endings increase plausibility over the detector alone. A read-only hook on the frozen encoder saves the original input vectors on Colab. The first case must match the original driver, and every regenerated baseline candidate and score must match before comparison. No finished text guides the proposals.

Each new normalized ending is inserted at a random position in the existing masked packet. Shared endings receive the same grade across both studies. The original option order is preserved under deletion of the additions. The two studies are paired and share a reading. They cannot be counted as independent groups.

### What did training add?

For the 83 finished-text pools, `weight_control.py` recovers the standardized frozen detector score by subtracting the Skywork and original contributions from the stored frozen mixture. It applies the same extra weight of 0.90 as the trained variant. Repeating the calculation for the trained detector reproduced every chosen index. This additional check was designed after reading the initial results. The 31 disagreements were shuffled and both options were reviewed without labels. The original grade was retained for every text already read on the same prompt. To reproduce, run `weight_control.py prepare`, score `disagreements.json` in `recheck.csv` and run `weight_control.py analyze`.

The pre-decode control was locked before generation on the next 96 prompts. In `soft_control.py`, the baseline joint score already includes a token penalty from the frozen detector. The control adds 0.90 times that same penalty, while the trained method adds 0.90 times the penalty from the updated detector. The same 32 distributions are used for both. This separates adaptation from putting more emphasis on fluency. As with the last-sentence search, only novel options join the shared reading.

## Files and reproduction

- `build_notebook.py` builds the private notebook from local sources and the protected modules in the original pilot. It does not submit it. `train_detector.py` requires the bounded Kaggle T4 environment. The submitted cells are authoritative for the private run.
- `smoke.py` checks shapes, gradients, base equivalence and serialization on synthetic examples in Colab. It does not step an optimizer. `test_revision.py` checks position constraints, padding, unchanged draws and score gates.
- The private `results/draftfree/2026-12-19/detector` directory contains the submission, the copy retrieved from Kaggle, output files and a checksum receipt. `receipt.py` verifies the uploaded cells, hardware, privacy and session-time totals.
- For the text comparison, prepare the small input files with `archive_screen.py pack` and `overlap.py reserve` in the private checkout. In Colab run `archive_screen.py infer` and `prepare`. Download the records and rate each option in `masked.json` without opening the method assignment.
- The [Colab research guide](../colab/README.md) gives the phase order, dependencies and recovery commands for the 96-case comparisons. The current workflow joins the reading sheets offline. The original study scorer remains available for independent reproduction.
- `reading_room.py` builds a self-contained comparison page from completed reports. It will reject inconsistent paired counts. These files contain private story text and stay outside the source repository.
