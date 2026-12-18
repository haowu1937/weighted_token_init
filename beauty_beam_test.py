"""Compare the optimized constraint with the pinned author's implementation."""
import importlib.util
import json
import os
from pathlib import Path
import unittest

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from beauty_beam import PrefixLogitsProcessor


def catalog(n):
    # All four positions use separate ranges, including the collision token.
    return {i: [i % 512, 512 + (i // 512) % 4, 1024 + (i // 2048) % 2,
                1536 + i // 4096] for i in range(n)}


class BeamTest(unittest.TestCase):
    def test_dead_prefix_and_catalog_isolation(self):
        for token in (1, 2):
            mask = PrefixLogitsProcessor(4, 4, {"a": [token, 5, 10, 15]}, 4, "cpu")
            ids = torch.tensor([[16, token, 5], [16, token, 4],
                                [16, token, 9], [16, 3 - token, 5]])
            scores = torch.zeros(4, 20)
            actual = mask(ids, scores)
            self.assertEqual(torch.isfinite(actual).nonzero().tolist(), [[0, 10]])
            self.assertEqual(actual[0, 10].item(), 0)
        with self.assertRaises(ValueError):
            PrefixLogitsProcessor(4, 4, {"a": [1, 5, 8, 11]}, 4, "cpu")

    @unittest.skipUnless("OFFICIAL_FIXTURE" in os.environ, "requires authors' checkout")
    def test_official_parity(self):
        source = Path(os.environ["OFFICIAL_FIXTURE"]) / "scripts/sid-retriever/models.py"
        spec = importlib.util.spec_from_file_location("official_models", source)
        official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official)
        self.check_mapping(official, catalog(12101))
        if os.environ.get('BEAUTY_CHECK_CATALOG')=='1':
            for n in (7,8):
                p=Path(os.environ['OFFICIAL_FIXTURE'])/f'temp_files/results_beauty/0-{n}TR_9-10TE/rqvae-collab/only_0-{n}TR_clusters_colisionless.json'
                self.check_mapping(official,json.loads(p.read_text()))

    def check_mapping(self, official, mapping):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(42)
        args = (4, 512, mapping, 500, device)
        ref = official.CorrectItemsLogitsProcessorGPT(*args)
        fast = PrefixLogitsProcessor(*args)
        codes = torch.tensor(list(mapping.values()), device=device)
        # Repeated, reordered, unseen and out-of-codebook prefixes.
        beams = codes[torch.randint(len(codes), (37,), device=device)]
        beams[:2] = beams[2].clone()
        beams[-1] = torch.tensor([0, 1023, 1535, 2047], device=device)
        beams[-2, 0] = 2049
        prompt = torch.full((len(beams), 9), 2048, device=device)
        for depth in range(4):
            ids = torch.cat([prompt, beams[:, :depth]], dim=1)
            for dtype in (torch.float32, torch.float16):
                scores = torch.randn(len(ids), 2100, device=device, dtype=dtype)
                scores[:, ::13] = -torch.inf
                self.assertTrue(torch.equal(ref(ids, scores.clone()), fast(ids, scores.clone())))

        # Exercise real beam reordering and compare every returned SID in rank order.
        config = GPT2Config(vocab_size=2100, n_positions=16, n_embd=16,
                            n_layer=1, n_head=2, bos_token_id=2097,
                            eos_token_id=2098, pad_token_id=2099)
        model = GPT2LMHeadModel(config).eval().to(device)
        def decode(processor):
            return model.generate(input_ids=prompt[:1], attention_mask=torch.ones_like(prompt[:1]),
                                  num_beams=500, num_return_sequences=500, max_new_tokens=4,
                                  do_sample=False, use_cache=True, logits_processor=[processor])
        expected = decode(ref)
        actual = decode(fast)
        self.assertEqual(tuple(actual.shape), (500, 13))
        self.assertTrue(torch.equal(actual, expected))
        valid = {tuple(row) for row in mapping.values()}
        self.assertTrue(all(tuple(row) in valid for row in actual[:, -4:].tolist()))


if __name__ == "__main__":
    unittest.main()
