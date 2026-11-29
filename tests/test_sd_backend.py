"""No-download SD tests: channel wiring, erased context, gradients and sampling.

The optional integration test constructs small Diffusers UNet and ControlNet
instances with random weights.
"""

import copy
import io
import unittest
from unittest import mock
from importlib.util import find_spec
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from scdiffaug.sd_backend import (
    CONDITION_ORDER, SDDiffusion, SDGenerator, initialize_controlnet, sd_settings,
)


class ToyTokenizer:
    model_max_length = 3

    def __call__(self, prompts, **kwargs):
        ids = torch.tensor([[0 if not text else 2] * 3 for text in prompts])
        return SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids))


class ToyTextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(3, 8)
        with torch.no_grad():
            self.emb.weight[0].zero_()
            self.emb.weight[1].fill_(0.1)
            self.emb.weight[2].fill_(0.2)
        self.config = SimpleNamespace(use_attention_mask=False)

    def forward(self, ids, **kwargs):
        return (self.emb(ids),)


class ToyVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv2d(3, 4, 1)
        self.decoder = nn.Conv2d(4, 3, 1)
        self.config = SimpleNamespace(
            scaling_factor=0.18215, latent_channels=4, block_out_channels=(4, 4, 4, 4)
        )
        self.encode_inputs = []
        self.decode_grad_enabled = []

    def encode(self, x):
        self.encode_inputs.append(x.detach().clone())
        z = F.avg_pool2d(self.encoder(x), 8)
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: z, sample=lambda: z))

    def decode(self, z):
        self.decode_grad_enabled.append(torch.is_grad_enabled())
        image = self.decoder(F.interpolate(z, scale_factor=8, mode="nearest"))
        return SimpleNamespace(sample=image)


class ToyInpaintUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(9, 4, 1)
        nn.init.constant_(self.conv_in.weight, 0.025)
        nn.init.zeros_(self.conv_in.bias)
        self.config = SimpleNamespace(in_channels=9, out_channels=4)
        self.inputs = []

    def forward(self, x, t, encoder_hidden_states, down_block_additional_residuals,
                mid_block_additional_residual, **kwargs):
        self.inputs.append(x.detach().clone())
        text = encoder_hidden_states.mean((1, 2))[:, None, None, None]
        out = self.conv_in(x) + text
        out = out + sum(down_block_additional_residuals) + mid_block_additional_residual
        return (out,)


class ToyControlNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(9, 4, 1)
        self.condition = nn.Conv2d(5, 4, 1)
        nn.init.constant_(self.condition.weight, 0.01)
        nn.init.zeros_(self.condition.bias)
        self.config = SimpleNamespace(in_channels=9, conditioning_channels=5)
        self.inputs = []

    @classmethod
    def from_unet(cls, unet, **kwargs):
        result = cls()
        result.conv_in.load_state_dict(unet.conv_in.state_dict())
        return result

    def register_to_config(self, **kwargs):
        for name, value in kwargs.items():
            setattr(self.config, name, value)

    def forward(self, x, t, encoder_hidden_states, controlnet_cond, conditioning_scale, **kwargs):
        self.inputs.append(x.detach().clone())
        resized = F.interpolate(controlnet_cond, x.shape[-2:], mode="area")
        residual = (self.conv_in(x) + self.condition(resized)) * conditioning_scale * 0.1
        return (residual,), residual


class ToyScheduler:
    def __init__(self):
        self.config = SimpleNamespace(prediction_type="epsilon", num_train_timesteps=20)
        self.alphas_cumprod = torch.linspace(0.99, 0.9, 20)
        self.init_noise_sigma = 1.0
        self.predictions = []

    def add_noise(self, z, eps, t):
        a = self.alphas_cumprod.to(z.device)[t][:, None, None, None]
        return a.sqrt() * z + (1 - a).sqrt() * eps

    def set_timesteps(self, n, device):
        self.timesteps = torch.linspace(19, 0, n, device=device).long()
        self.predictions = []

    def scale_model_input(self, z, timestep):
        return z

    def step(self, pred, timestep, z, **kwargs):
        self.predictions.append(pred.detach().clone())
        return (z - pred * 0.05,)


class ToyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 2, 1)

    def forward(self, x):
        e, k = self.conv(x).sigmoid().chunk(2, dim=1)
        return e, k


class ToyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(3, 5)

    def forward(self, x):
        f = x.mean((2, 3))
        return self.head(f), F.normalize(f, dim=1)


def fixture(size=32):
    x = torch.rand(2, 3, size, size) * 0.6 + 0.2
    mask = torch.zeros(2, 1, size, size)
    mask[:, :, size // 4:3 * size // 4, size // 4:3 * size // 4] = 1
    geo = {
        "mask": mask, "soft": mask.clone(), "contour": mask * 0.5,
        "wire": mask * 0.3, "points": torch.zeros(2, 32, 2),
    }
    # Include a real normal target in the same objective as a loose-wire target.
    labels = torch.tensor([0, 4])
    cfg = {
        "sampling_steps": 4, "sampling_eta": 0, "edit_strength": 1.0,
        "mask_weight": 2, "ssim_weight": 0.5, "inside_edge_weight": 1,
        "margin": 1.0, "diversity_sigma": 0.5,
        "loss_weights": {name: 1.0 for name in ("diff", "def", "bg", "edge", "skel", "cls", "div")},
        "sd": {"gradient_checkpointing": True, "text_dropout": 0.0},
    }
    return x, labels, geo, cfg


def toy_model(cfg):
    unet = ToyInpaintUNet()
    return SDGenerator(
        initialize_controlnet(unet, ToyControlNet), ToyVAE(), ToyTextEncoder(),
        ToyTokenizer(), unet, sd_settings(cfg),
    )


class SDBackend(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        torch.set_num_threads(2)

    def test_controlnet_uses_four_latents_while_unet_remains_nine(self):
        unet = ToyInpaintUNet()
        original = unet.conv_in.weight.detach().clone()
        controlnet = initialize_controlnet(unet, ToyControlNet)
        self.assertEqual(controlnet.conv_in.in_channels, 4)
        self.assertEqual(controlnet.config.in_channels, 4)
        self.assertEqual(controlnet.config.conditioning_channels, 5)
        self.assertEqual(unet.conv_in.in_channels, 9)
        torch.testing.assert_close(controlnet.conv_in.weight, original[:, :4])
        torch.testing.assert_close(unet.conv_in.weight, original)

    def test_masked_condition_does_not_reveal_target_pixels(self):
        x, labels, geo, cfg = fixture()
        model = toy_model(cfg)
        changed = x * (1 - geo["mask"]) + (1 - x) * geo["mask"]
        first = SDDiffusion.prepare(model, x, geo, None, 1)[0]
        second = SDDiffusion.prepare(model, changed, geo, None, 1)[0]
        torch.testing.assert_close(first, second)
        self.assertEqual(first.shape, (2, 4, 4, 4))
        # The encoded RGB is zero in the erased region, before any VAE operation.
        encoded = torch.cat(model.components.vae.encode_inputs[:2])
        self.assertEqual(float((encoded * geo["mask"]).abs().sum()), 0)

    def test_auxiliary_losses_backpropagate_through_frozen_vae_and_unet(self):
        x, labels, geo, cfg = fixture()
        cfg["loss_weights"]["diff"] = 0.0  # Do not let denoising hide a detached decoder.
        model = toy_model(cfg).train()
        detector, baseline = ToyDetector().requires_grad_(False), ToyClassifier().requires_grad_(False)
        process = SDDiffusion(ToyScheduler(), ToyScheduler())
        rivals = ~torch.eye(5, dtype=torch.bool)
        loss, terms = process.objective(model, x, labels, geo, baseline, detector, rivals, 3, cfg)
        self.assertEqual(set(terms), set(cfg["loss_weights"]) - {"diff"})
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None), 0)
        for module in (model.components.vae, model.components.unet, model.components.text_encoder, detector, baseline):
            self.assertTrue(all(p.grad is None for p in module.parameters()))
        self.assertIn(True, model.components.vae.decode_grad_enabled)
        self.assertEqual(model.controlnet.inputs[0].shape[1], 4)
        self.assertEqual(model.components.unet.inputs[0].shape[1], 9)

    def test_diffusion_only_skips_auxiliaries_but_keeps_structural_conditions(self):
        x, labels, geo, cfg = fixture()
        cfg["loss_weights"] = {name: float(name == "diff") for name in cfg["loss_weights"]}
        model = toy_model(cfg).train()
        detector = ToyDetector().requires_grad_(False)
        baseline = mock.Mock(side_effect=AssertionError("disabled feedback classifier was called"))
        process = SDDiffusion(ToyScheduler(), ToyScheduler())
        with mock.patch.object(model, "decode", side_effect=AssertionError("disabled decoder was called")), \
                mock.patch.object(detector, "forward", wraps=detector.forward) as predict:
            loss, terms = process.objective(model, x, labels, geo, baseline, detector, None, 3, cfg)
            self.assertEqual(set(terms), {"diff"})
            self.assertEqual(predict.call_count, 1)
            torch.testing.assert_close(predict.call_args.args[0], x)
            loss.backward()
        baseline.assert_not_called()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None), 0)

    def test_only_low_noise_examples_are_decoded_for_auxiliary_losses(self):
        x, labels, geo, cfg = fixture()
        cfg["sd"]["aux_max_timestep"] = 2
        model = toy_model(cfg).train()
        process = SDDiffusion(ToyScheduler(), ToyScheduler())
        with mock.patch("torch.randint", return_value=torch.tensor([0, 19])), \
                mock.patch.object(model, "decode", wraps=model.decode) as decode:
            _, terms = process.objective(model, x, labels, geo, None, None, None, 1, cfg)
            self.assertEqual(decode.call_args.args[0].shape[0], 1)
            self.assertEqual(set(terms), {"diff", "def", "bg"})
        with mock.patch("torch.randint", return_value=torch.tensor([3, 19])), \
                mock.patch.object(model, "decode") as decode:
            _, terms = process.objective(model, x, labels, geo, None, None, None, 1, cfg)
            decode.assert_not_called()
            self.assertEqual(set(terms), {"diff"})

    def test_zero_active_loss_is_rejected_before_model_work(self):
        x, labels, geo, cfg = fixture()
        cfg["loss_weights"] = {name: 0.0 for name in cfg["loss_weights"]}
        model = toy_model(cfg)
        process = SDDiffusion(ToyScheduler(), ToyScheduler())
        with self.assertRaisesRegex(ValueError, "positive weight"):
            process.objective(model, x, labels, geo, None, None, None, 0, cfg)
        self.assertEqual(model.components.vae.encode_inputs, [])

    def test_cfg_batches_and_exact_pixel_preservation(self):
        x, labels, geo, cfg = fixture()
        model = toy_model(cfg)
        process = SDDiffusion(ToyScheduler(), ToyScheduler())
        torch.manual_seed(81)
        result = process.sample(model, x, labels, geo, None, 1, cfg)
        self.assertEqual(len(process.scheduler.predictions), cfg["sampling_steps"])
        self.assertEqual(model.controlnet.inputs[0].shape, (4, 4, 4, 4))
        self.assertTrue(torch.equal(result[geo["soft"].expand_as(x) == 0], x[geo["soft"].expand_as(x) == 0]))
        self.assertTrue(torch.isfinite(result).all())
        first_guided = process.scheduler.predictions[0]
        model.settings["guidance_scale"] = 1.0
        torch.manual_seed(81)
        process.sample(model, x, labels, geo, None, 1, cfg)
        first_conditional = process.scheduler.predictions[0]
        # Toy UNet changes by 0.2 for the conditional text; CFG7.5 adds 6.5*0.2.
        torch.testing.assert_close(first_guided - first_conditional, torch.full_like(first_guided, 1.3))

    def test_whole_image_ablation_and_adapter_only_checkpoint(self):
        x, labels, geo, cfg = fixture()
        model = toy_model(cfg)
        effective = SDDiffusion.effective_geometry(geo, 0)
        self.assertTrue((effective["mask"] == 1).all())
        self.assertTrue((effective["soft"] == 1).all())
        self.assertTrue((geo["mask"] == 0).any())  # Never mutate caller geometry.
        context = SDDiffusion.prepare(model, x, effective, None, 0)
        encoded = torch.cat(model.components.vae.encode_inputs)
        self.assertEqual(float(encoded.abs().sum()), 0)
        self.assertEqual(float(context[2][:, 2:].abs().sum()), 0)
        model.training_row_summary = {"policy": "annotated_observed_subset", "per_class": {
            "zc": {"selected": 1, "excluded": 2}}}
        state = copy.deepcopy(model.state_dict())
        self.assertTrue(all(k.startswith("controlnet.") or k == "_extra_state" for k in state))
        self.assertEqual(state["_extra_state"]["condition_order"], list(CONDITION_ORDER))
        self.assertEqual(state["_extra_state"]["resolved_commit_hash"], "unknown")
        stream = io.BytesIO()
        torch.save(state, stream)
        stream.seek(0)
        state = torch.load(stream, weights_only=True)
        other = toy_model(cfg)
        other.load_state_dict(state, strict=True)
        self.assertEqual(other.training_row_summary, model.training_row_summary)
        for a, b in zip(model.parameters(), other.parameters()):
            torch.testing.assert_close(a, b)

    def test_checkpoint_rejects_changed_base_revision_and_prompt_mapping(self):
        _, _, _, cfg = fixture()
        model = toy_model(cfg)
        model.resolved_commit_hash = "a" * 40
        state = copy.deepcopy(model.state_dict())
        self.assertEqual(state["_extra_state"]["resolved_commit_hash"], "a" * 40)
        for key, value in (("base_model_id", "another/base"), ("revision", "new-revision"),
                           ("resolved_commit_hash", "b" * 40), ("prompt_map", {"zc": "different"})):
            altered = copy.deepcopy(state)
            altered["_extra_state"][key] = value
            with self.assertRaises(ValueError):
                model.load_state_dict(altered, strict=True)

    @unittest.skipUnless(find_spec("diffusers") is not None, "optional Diffusers package is not installed")
    def test_tiny_real_diffusers_controlnet_gradient_and_ddim_sampling(self):
        from diffusers import ControlNetModel, DDIMScheduler, DDPMScheduler, UNet2DConditionModel

        x, labels, geo, cfg = fixture(64)
        cfg["sampling_steps"] = 2
        unet = UNet2DConditionModel(
            sample_size=8, in_channels=9, out_channels=4, layers_per_block=1,
            block_out_channels=(8, 16),
            down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
            cross_attention_dim=8, attention_head_dim=2, norm_num_groups=4,
        )
        controlnet = initialize_controlnet(unet, ControlNetModel)
        controlnet.enable_gradient_checkpointing()
        model = SDGenerator(controlnet, ToyVAE(), ToyTextEncoder(), ToyTokenizer(), unet, sd_settings(cfg))
        train = DDPMScheduler(num_train_timesteps=20, prediction_type="epsilon")
        process = SDDiffusion(train, DDIMScheduler.from_config(train.config, clip_sample=False))
        detector, baseline = ToyDetector().requires_grad_(False), ToyClassifier().requires_grad_(False)
        loss, terms = process.objective(model.train(), x, labels, geo, baseline, detector, ~torch.eye(5, dtype=torch.bool), 3, cfg)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in controlnet.parameters() if p.grad is not None), 0)
        self.assertTrue(all(p.grad is None for p in unet.parameters()))
        result = process.sample(model, x, labels, geo, detector, 3, cfg)
        self.assertEqual(result.shape, x.shape)
        self.assertTrue(torch.isfinite(result).all())
        outside = geo["soft"].expand_as(x) == 0
        self.assertTrue(torch.equal(result[outside], x[outside]))


if __name__ == "__main__":
    unittest.main()
