# A shared prior for short endings

The original event prior and a [block diffusion model](https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1) score one set of unfinished positions. The external model is the dLLM team's block-diffusion adaptation of Qwen3 0.6B. See the [dLLM paper](https://arxiv.org/abs/2602.22661) and [BD3-LM](https://arxiv.org/abs/2503.09573) for the underlying models. This implementation uses the installed Transformers library, the public weight tensors, tokenizer vocabulary and model configuration. It runs no downloaded modeling code.

## How an ending is formed

1. Predict three short lengths from the opening and a random seed with the original length head. Fix a period at each predicted sentence boundary. No reference length enters the generator.
2. Encode the opening once for the diffusion model. Use left alignment padding in the attention layout so the entire continuation fits in one 32-slot block. Only the original story instructions and opening are cached.
3. At every step both models see their own current mixture of word embeddings. Each scores all open positions using context on both sides. Keep word spellings that fit in a single token in each vocabulary. Combine scores in this shared vocabulary, with separate capitalization choices at the beginning of a sentence.
4. Use the same weights for both models' new word mixtures. Neither side gets text decoded from the other. The states can become concentrated around a single word.
5. Pass the BERT vectors through the existing frozen Stage 1, two natural-velocity updates and the decoder. Both the original joint selector and detector-adjusted selector work on soft distributions. Final words are read only after both decisions.

This experiment asks whether the separate model can improve which options are produced. It also changes punctuation, word support, sampling and computation. The shared vocabulary excludes unfamiliar names, many contractions and multi-piece words. The test does not isolate the contribution of a single weight or layer.

## Colab development checks

Use the prepared research checkout with the original private weights. Run the first command in the online Colab environment. Use the isolated offline Python environment for the remaining two.

```sh
python kaggle/stage2/diffusion/block_model.py
python kaggle/stage2/diffusion/test_block.py
python kaggle/stage2/diffusion/pilot.py --draws 4
```

The integration test checks spelling alignment, information from each direction and ignored padding. It verifies that repeating a denoising pass leaves the opening cache unchanged and that the cache agrees with a full bidirectional forward pass. The pilot uses three fixed development openings. Its output is separate from all scored packets.

The default pilot gave six endings out of twelve with a four-word sequence copied from the opening. A second run increased the priority of earlier sentence regions and applied a cost to expected matches of two to four words. This reduced the number to one of twelve. A third run also supplied the prompt as the start of an assistant response and had zero such copies, but several continuations were grammatically broken. The second setting was retained. The three results concern only the development sample. The effect of the cost alone cannot be separated from the priority change.

```sh
python kaggle/stage2/diffusion/test_shared.py
python kaggle/stage2/diffusion/pilot.py --draws 4 --bias 1.2 --guard 1
python kaggle/stage2/diffusion/pilot.py --draws 4 --bias 1.2 --guard 1 --prefill
```

## Matched comparison

Use the same 96 short openings as the soft revision. Compare the shared prior to the first eight draws from the original generator, with matching random seeds and length triples. The initial random arrays are identical. The vocabulary, likelihoods, scheduling and compute per draw vary. The original joint score chooses the primary winner in each pool.

A control repeats the new sampling rules with the diffusion weight at zero. It retains the restricted vocabulary, punctuation, scheduling, repetition costs and original event model. A separate check ranks the shared-prior candidates with the trained detector. A separate process uses the pinned Skywork classifier to choose completed texts from each eight-draw pool. That classifier has no way to change a candidate or return words to a generator.

Run the following commands in the private Colab checkout. The original revision design and all 96 original cases must be available for the full run. The assisted64 design identifies the preceding comparison. Only the final offline join reads its outputs.

```sh
python kaggle/stage2/diffusion/comparison.py reserve --weight .6 --bias 1.2 --guard 1
python kaggle/stage2/diffusion/comparison.py generate
python kaggle/stage2/diffusion/comparison.py rank
python kaggle/stage2/colab/collect.py mixed
```

Download and import the verified records as described in the [Colab guide](../colab/README.md). With all five bundles present, use `comparison.py packet` and assign one grade to each distinct choice in `mixed/masked.json`. Save `mixed/grades.csv` in the editor, then use `comparison.py score`. The four earlier packets retain their original ordering after the new options are removed. The same opening always uses the same grade for an identical normalized text. These panels share openings and cannot be combined as independent estimates.
