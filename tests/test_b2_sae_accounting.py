import unittest

import torch

from models.interplm.b2_sae_accounting import (
    _make_patch,
    _sae_hook_module,
    _scope_indices,
)


class TestSAEAccounting(unittest.TestCase):
    def test_reconstruction_and_residual_channels_sum_to_raw_clean_patch(self):
        generator = torch.Generator().manual_seed(7)
        clean = torch.randn(8, 5, generator=generator)
        corrupt = torch.randn(8, 5, generator=generator)
        clean_reconstruction = torch.randn(8, 5, generator=generator)
        corrupt_reconstruction = torch.randn(8, 5, generator=generator)
        indices = [2, 5]
        raw = _make_patch(
            clean,
            corrupt,
            clean_reconstruction,
            corrupt_reconstruction,
            method="raw_clean",
            indices=indices,
        )
        summed = _make_patch(
            clean,
            corrupt,
            clean_reconstruction,
            corrupt_reconstruction,
            method="sae_plus_residual_delta",
            indices=indices,
        )
        torch.testing.assert_close(raw, summed)
        untouched = [0, 1, 3, 4, 6, 7]
        torch.testing.assert_close(raw[untouched], corrupt[untouched])

    def test_scope_indices_use_esm_token_coordinates(self):
        self.assertEqual(
            _scope_indices(
                "target_partners",
                target_position=4,
                partner_positions=[9, 2, 9],
                sequence_length=12,
            ),
            [2, 4, 9],
        )
        self.assertEqual(
            _scope_indices(
                "all_tokens",
                target_position=4,
                partner_positions=[9, 2],
                sequence_length=3,
            ),
            [1, 2, 3],
        )

    def test_final_layer_uses_post_layer_norm_hook_point(self):
        class Encoder:
            def __init__(self):
                self.layer = [object(), object(), object()]
                self.emb_layer_norm_after = object()

        class Esm:
            def __init__(self):
                self.encoder = Encoder()

        class Config:
            num_hidden_layers = 3

        class Model:
            def __init__(self):
                self.esm = Esm()
                self.config = Config()

        model = Model()
        module, point = _sae_hook_module(model, 3)
        self.assertIs(module, model.esm.encoder.emb_layer_norm_after)
        self.assertEqual(point, "post_final_layer_norm")
        module, point = _sae_hook_module(model, 2)
        self.assertIs(module, model.esm.encoder.layer[1])
        self.assertEqual(point, "transformer_block_output")


if __name__ == "__main__":
    unittest.main()
