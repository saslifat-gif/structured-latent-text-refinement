"""Colab CPU check of the submitted modules. Never constructs an optimizer."""
import os
from pathlib import Path
import tempfile

if __name__ == "__main__" and not Path("/content").is_dir():
    raise SystemExit("Run this check on Colab")

import torch
from transformers import BertTokenizerFast

from continuous import BERT, REV, EmbeddingPrior
from quality import ELECTRA, ELECTRA_REV, electra_model
from stories import prepare
from token_detector import (PRIOR_SHA, RANK, attach, factors, paired_logits,
                            paired_loss, restore, synthetic)
from train_detector import validate, validation_cases


def smoke():
    torch.manual_seed(921)
    torch.set_num_threads(2)
    tok = BertTokenizerFast.from_pretrained(BERT, revision=REV, local_files_only=True)
    assert tok.get_vocab() == BertTokenizerFast.from_pretrained(
        ELECTRA, revision=ELECTRA_REV, local_files_only=True).get_vocab()
    # Use an unadapted public BERT for the shape/gradient check. Kaggle strictly
    # loads the private event checkpoint and verifies the complete file hash.
    prior = EmbeddingPrior().eval().requires_grad_(False)
    detector = electra_model(offline=True)
    data = [
        ("Ava kept a garden. The ground was dry.", "She watered each row. Flowers grew at last. The bees returned."),
        ("Mira found a scarf. There was no name on it.", "She left it at the desk. A guest returned. He thanked her."),
        ("The bridge was closed. They took the ferry.", "The crossing was calm. They arrived early. Everyone was relieved."),
        ("A friend brought a cake. Sam found a knife.", "Sam cut six slices. He passed them around. Everyone ate one.")
    ]
    blocked = {"pilot": [("This opening is excluded.", "Unused.")]}
    x, y, lengths = prepare(tok, data, blocked)
    assert len(x) == len(data)
    cases = validation_cases(prior, (x, y, lengths), batch_size=4)
    before = validate(detector, cases)
    attach(detector).eval()
    after = validate(detector, cases)
    assert before == after
    params = factors(detector)
    assert {id(p) for p in params.values()} == {id(p) for p in detector.parameters() if p.requires_grad}
    altered, active, stop = synthetic(prior, x, y, lengths, rate=.45, omit_second=True)
    assert torch.equal(y[~active], altered[~active])
    assert altered.ne(y).any()
    clean, noisy = paired_logits(detector, x, y, altered, active, stop)
    loss = paired_loss(clean, noisy, y != altered, active)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values())
    assert any(p.grad.abs().sum() > 0 for p in params.values())
    assert not any(p.grad is not None for p in prior.parameters())
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "test.pt"
        torch.save(dict(config=dict(model=ELECTRA, revision=ELECTRA_REV,
                                    prior_sha256=PRIOR_SHA, rank=RANK),
                        adapter={k: v.detach() for k, v in params.items()}), path)
        copy = restore(electra_model(offline=True), path)
        assert validate(copy, cases) == before
        print("PASS", len(x), "examples", sum(p.numel() for p in params.values()),
              "adapter parameters", path.stat().st_size, "bytes, no optimizer step")


if __name__ == "__main__":
    smoke()
