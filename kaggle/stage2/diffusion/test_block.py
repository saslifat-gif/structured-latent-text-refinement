"""Colab integration test for the score-only block model."""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from block_model import Block, instruction, MASK, EOS, WIDTH


@unittest.skipUnless(Path("/content").is_dir(), "Requires a hosted Colab runtime")
def test():
    if not Path("/content").is_dir() or not __debug__:
        raise SystemExit("Run this check in a prepared Colab runtime")
    import torch
    from runtime import tokenizer
    torch.set_num_threads(2)
    tok = tokenizer()
    with torch.inference_mode():
        block = Block(tok.get_vocab())
        print("Vocabulary sizes", [v.shape[1] for v in block.vocab], flush=True)
        names = {idx: word for word, idx in tok.get_vocab().items()}
        for pairs in block.vocab:
            assert all(names[b] == block.tok.id_to_token(q).lstrip("Ġ").lower() for b, q in pairs.T.tolist())
        prompt = "Iris heard the doorbell. Her package had finally arrived."
        prefix = block.prefix(prompt, 2)
        size = prefix.length
        inputs = torch.full((2, WIDTH), MASK, dtype=torch.long)
        inputs[:, 22] = EOS
        active = torch.arange(WIDTH)[None].expand_as(inputs) <= 22
        state = block.embed(inputs)
        initial = block.hidden(prefix, state, active)
        assert initial.isfinite().all() and torch.equal(initial[0], initial[1])
        assert prefix.keys.get_seq_length() == size
        # Compare with one attention matrix over the entire padded opening and suffix.
        ids = torch.tensor([block.tok.encode(instruction(prompt), add_special_tokens=False).ids])
        all_state = torch.cat((block.embed(ids), state[:1]), 1)
        groups = (torch.arange(WIDTH + size) - size) // WIDTH
        allow = (groups[:, None] >= groups[None, :]) & (torch.arange(size + WIDTH)[None] <= size + 22)
        mask = {"full_attention": allow[None, None]}
        full = block.model(inputs_embeds=all_state, attention_mask=mask, use_cache=False)
        expected = full.last_hidden_state[:, -WIDTH:]
        error = (initial[:1] - expected).abs().max().item()
        print("Peak hidden difference from full attention", error, flush=True)
        torch.testing.assert_close(initial[:1], expected, rtol=.002, atol=.003)
        # A token after the inspected position matters. A token outside the length must not.
        ids = inputs.clone()
        ids[0, 19] = block.period
        ids[1, 26] = block.period
        changed = block.hidden(prefix, block.embed(ids), active)
        diff = (initial[0, 2] - changed[0, 2]).abs().max().item()
        assert diff > 1.e-4 and torch.equal(initial[1, :23], changed[1, :23])
        ids[0] = inputs[0]
        ids[0, 3] = block.period
        revised = block.hidden(prefix, block.embed(ids), active)
        assert (initial[0, 19] - revised[0, 19]).abs().max().item() > 1.e-4
        assert torch.equal(initial, block.hidden(prefix, state, active))
        assert prefix.keys.get_seq_length() == size
        print("Checked two-sided context, ignored padding, cache reuse and whole-block agreement")


if __name__ == "__main__":
    test()
