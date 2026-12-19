# DraftFree on Colab

Use the Mac to edit the code and to move files. The model runs in a hosted Google Colab CPU runtime. The separate detector training notebook runs on Kaggle.

## Run a story

The private workspace contains `results/draftfree/2026-12-19/DraftFree-Colab.ipynb`. In Colab choose **File → Upload notebook**, select that file and use a hosted CPU runtime. The first two cells unpack the embedded source and prepare isolated dependencies under `/content/df19`. The third cell checks every checkpoint. The last cell accepts an opening, a seed and a number of candidates. The notebook does not include model weights, user credentials or test stories. Its source files are readable in the runtime's Files panel.

**Original** takes the opening and random noise. **Soft revision** adds a detector that can change the chosen candidate. It checks up to two interior positions and accepts an update only if it improves the adjusted score without lowering the original score. The parallel decoder can change other positions as well. **Extra endings** keeps every original draw and proposes three alternative last sentences for each of four leading candidates. It compares the enlarged pool using the same detector. Both experiments display the first draw and original selection alongside the alternatives.

**Shared prior** combines the event model with a public block diffusion model at each update. This mode needs the detector and downloads about 1.5 GB to Colab on first use. The model download runs in a separate process with no story input. The form displays the first draw, the original selector and the detector-adjusted selector on the new pool. The [shared prior notes](../diffusion/README.md) describe the word restrictions and the matched test.

## Use the terminal in an editor

From the project root with the authenticated Colab CLI already installed, start a named CPU session and prepare the private files. Omit `--copy-files` when the model files are already in that runtime. The copy option sends about 2.08 GB to your own Colab runtime in small pieces. Repeating it against the same runtime skips verified files and already received pieces. No access links or tokens are passed to the notebook.

```sh
colab --auth oauth2 new -s draftfree-lab
python3 kaggle/stage2/colab/remote.py --session draftfree-lab prepare --copy-files
python3 kaggle/stage2/colab/remote.py --session draftfree-lab generate "Iris heard the doorbell. Her package had finally arrived." --seed 42 --draws 8
colab --auth oauth2 stop -s draftfree-lab
```

The client uses the source bundle and file digests in the generated notebook. After editing an inference module, rebuild with `python3 kaggle/stage2/colab/build_lab.py` and repeat `prepare` on the same runtime. The lightweight builder needs the private detector receipt. Enter `--original` after the opening to use just the original selector, `--extend` for extra endings or `--shared` for the two-prior generator. The default includes soft revision if the detector is present. Choose 4, 8, 16 or 32 initial draws. The main comparison uses 32 and the separate shared-prior comparison uses eight. A four-draw run only checks that the interface works.

## Required files

| Filename | Source | Role |
| --- | --- | --- |
| `stage1_rocstories_768_best.pt` | Private 32-slot Stage 1 decoder | Frozen readout |
| `continuous.pt` | DraftFree Embedding Prior | Geometry, flow and initial prior |
| `events.pt` | DraftFree Events | Adapted soft prior |
| `judge.pt` | DraftFree Story Judge | Original coherence score |
| `detector.pt` | DraftFree Token Detector | Optional trained detector and revision |

The first four files are required for the full original selector. Put files directly in `/content` for the notebook upload workflow. For terminal copying, leave the first four in the existing study layout, with Stage 1 in `../model` and the remaining three in the corresponding output directories under `results/draftfree/2026-12-18`. The optional adapter comes from `results/draftfree/2026-12-19/detector/output`. The terminal copy option expects the adapter to be present as well.

## Research records

`bundle.py` builds `private-recovery.zip` in the dated results directory, separate from the portable source release. This file contains private evaluation texts, prior controls, the historical pair review and any resumed candidate records. Keep it private. It contains no model weights or new reading sheets. `collect.py` exports the JSON and CSV results from a named study and checks a SHA-256 manifest before importing them. It refuses to overwrite differing local files.

### Continue on a prepared Colab CPU

The research checkout is `/content/df19/repo`. It is independent of the notebook’s small demo checkout. Restore only your own verified recovery archive into a clean research checkout. Use the same dependency directories under `/content/df19` as the notebook. Evaluation also needs the historical private `reader.pt`, the public ROCStories snapshot pinned in `stories.py` and the exact public classifier, language model and embedding revisions in `research.py`. The detector checkpoint goes under `results/draftfree/2026-12-19/detector/output`. The recovery archive has no saved runtime or embedded login.

From the research checkout **in Colab**, run each needed phase separately. The driver blocks local model execution and disables network access for model loading. The original input arrays for the extra endings stay in `/content/df19/branch-inputs`. After a restart, the revision phase can rebuild them from the recorded seeds. A mismatch between an old and replayed pool stops the run.

```sh
python kaggle/stage2/colab/research.py check
python kaggle/stage2/colab/research.py fresh
python kaggle/stage2/colab/research.py revision
python kaggle/stage2/colab/research.py branches
python kaggle/stage2/colab/research.py facts
python kaggle/stage2/colab/research.py archive
python kaggle/stage2/colab/collect.py fresh
```

The registered frozen-detector control runs after the revision evaluation when `soft-control/design.json` is present. A new private checkout can create that file by running `detector/study.py reserve`, `detector/branch_study.py reserve` and `detector/soft_control.py reserve` from the Stage 2 directory with the isolated Python dependencies, before any revision cases are generated. The control requires the cached Stage 1 inputs. Use `research.py control` from the Colab script directory to resume just that part.

Collect each completed phase by replacing `fresh` with its name. Also collect `soft-control` separately. Download the matching `/content/df19/NAME-records.zip` and retain the digest printed by the exporter. From the editor use `python3 kaggle/stage2/colab/collect.py NAME --import-file FILE --sha256 DIGEST`. A new packet can be imported incrementally. The code bundle alone cannot reconstruct private model files or the assisted controls.

**Resume a long run.** For intervals of at most 16 completed revision cases, run `python kaggle/stage2/colab/states.py pack START STOP` on Colab. Case numbers begin at zero and STOP is excluded. Download the named zip and save the printed SHA-256 in a private folder. First import the matching revision records. Then check the state files in the editor with `python3 kaggle/stage2/colab/states.py verify FILE SHA256`. This compares bytes only. For a restarted Colab runtime, restore the matching source and results first, copy the verified zip and use `restore FILE SHA256` on Colab. Both the original case digest and the study design must match. Conflicting inputs are left untouched. The uncompressed tensors take about 3.2 MB per opening and remain separate from the source release.

### Add the wider assisted comparison

The original 64-slot, 3% word-drop control runs in a separate process with the [public prior and encoder](https://huggingface.co/lifatsastain/structured-latent-text-refinement/tree/dec3742437bd72097e8d007315779a84bfc061fb). It checks both weight files and reproduces the first 16 older drafts and their outputs before reading the new answer file. The earlier 32-slot, 5% joint model is a different control. No assisted output is an input to prompt-only generation.

In the research checkout, use `python kaggle/stage2/colab/assisted64.py reserve` after reserving the frozen detector control. Run the same script with `fetch` in the online Colab environment, then `infer` with the offline research dependencies. Collect and import `assisted64` like the other phases. This adds one method on the same 96 openings.

### Read the returned records

The small grade tables stay with the editor. After importing a completed packet, put one row per opening in its `grades.csv` with columns `number,grades`. Assign one digit from 0 through 3 per unique ending in display order. The offline join projects those grades onto all underlying studies. It refuses mismatched text, missing choices and reordered cases. Choose the row for the final bundle that was included. Use just one reading sheet for these 96 openings.

| Last included bundle | Prepare | Only sheet to grade | Finish |
| --- | --- | --- | --- |
| Revision, branches and soft-control | `tally.py control_packet` | `soft-control/masked.json` | `tally.py control` |
| Plus assisted64 | `assisted64.py packet` | `assisted64/masked.json` | `assisted64.py score` |
| Plus mixed | `../diffusion/comparison.py packet` | `mixed/masked.json` | `../diffusion/comparison.py score` |

The commands below use Python 3.11 or newer with NumPy. They read small JSON and CSV records, tally grades and build the HTML. They use no model libraries. Run each one only once its corresponding results and grades are present.

```sh
python kaggle/stage2/colab/test_tally.py
python kaggle/stage2/colab/tally.py archive
python kaggle/stage2/colab/tally.py fresh
python kaggle/stage2/diffusion/comparison.py packet
python kaggle/stage2/diffusion/comparison.py score
python kaggle/stage2/colab/facts_tally.py
python3 kaggle/stage2/detector/reading_room.py
```

For the fact-pair reading use `pair,grades` and the symbols in the fact-check design. Each letter points to the better matching opening. Uppercase also requires a plausible continuation. A question mark means ambiguous.

The comparison page has no model code or network requests. Open `results/draftfree/2026-12-19/Read-the-endings.html` in a browser and choose **Hide methods** to read without labels. The two quality thresholds distinguish plausible continuations from natural ones. Personal preferences stay separate from the AI ratings. Export your choices before moving the HTML file or clearing browser data.
