"""Optional SD 1.5 inpainting + five-channel ControlNet backend.

The SD loader initializes the frozen base model and the trainable conditioning
branch. See ``docs/SD_BACKEND.md`` for the model inputs and sampling protocol.
"""

from contextlib import nullcontext
import math
from pathlib import Path
from types import SimpleNamespace
import warnings

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as gradient_checkpoint

from . import CLASSES, LOOSE
from .diffusion import blend, conditions, diversity_loss, margin_loss, region_l1, ssim


CONDITION_ORDER = ("binary_mask", "soft_mask", "target_edge", "body_contour", "wire")
DEFAULT_PROMPTS = {
    "zc": "A UAV inspection photograph of a normal intact electrical insulator, intact sheds and a securely attached tie wire.",
    "ps": "A UAV inspection photograph of an electrical insulator with a localized broken porcelain shed edge and visible material loss.",
    "zxst": "A UAV inspection photograph of an electrical insulator with a loose tie wire, a visible slack bent wire still attached to the fitting.",
}
SD_DEFAULTS = {
    "model_id": "stable-diffusion-v1-5/stable-diffusion-inpainting",
    "revision": None,
    "local_files_only": False,
    "dtype": "float32",
    "guidance_scale": 7.5,
    "controlnet_conditioning_scale": 1.0,
    "negative_prompt": "",
    "prompt_map": DEFAULT_PROMPTS,
    "train_targets": ["zc", "ps", "zxst"],
    "text_dropout": 0.1,
    "gradient_checkpointing": True,
    "gradient_accumulation_steps": 1,
    "vae_chunk_size": 1,
    "aux_max_timestep": None,
}


def sd_settings(cfg):
    out = dict(SD_DEFAULTS)
    out.update(cfg.get("sd", {}))
    out["prompt_map"] = {**DEFAULT_PROMPTS, **out.get("prompt_map", {})}
    if not isinstance(out["model_id"], str) or not out["model_id"]:
        raise ValueError("sd.model_id must be a nonempty model identifier or local directory")
    if out["revision"] is not None and not isinstance(out["revision"], str):
        raise ValueError("sd.revision must be a string or null")
    if any(not isinstance(k, str) or not isinstance(v, str) for k, v in out["prompt_map"].items()):
        raise ValueError("sd.prompt_map must map class names to text strings")
    if not isinstance(out["negative_prompt"], str):
        raise ValueError("sd.negative_prompt must be a string")
    if out["dtype"] not in {"float32", "float16", "bfloat16"}:
        raise ValueError("sd.dtype must be float32, float16 or bfloat16")
    if not 0 <= out["text_dropout"] < 1:
        raise ValueError("sd.text_dropout must be in [0,1)")
    if out["guidance_scale"] < 0 or out["controlnet_conditioning_scale"] < 0:
        raise ValueError("SD guidance scales must be nonnegative")
    for key in ("vae_chunk_size", "gradient_accumulation_steps"):
        if type(out[key]) is not int or out[key] < 1:
            raise ValueError(f"sd.{key} must be a positive integer")
    cutoff = out["aux_max_timestep"]
    if cutoff is not None and (type(cutoff) is not int or cutoff < 0):
        raise ValueError("sd.aux_max_timestep must be a nonnegative integer or null")
    if not out["train_targets"] or set(out["train_targets"]) - set(DEFAULT_PROMPTS):
        raise ValueError("sd.train_targets must be a nonempty subset of zc, ps, zxst")
    return out


def initialize_controlnet(unet, controlnet_class):
    """Copy real ControlNet blocks, adapting only its noisy-latent input 9 -> 4.

    SD inpainting's UNet takes [z_t(4), mask(1), masked-image latent(4)].
    ControlNet receives z_t(4), not that nine-channel concatenation. Its input
    convolution therefore copies exactly the first four pretrained input kernels;
    the original nine-channel UNet is left unchanged.
    """
    if int(unet.config.in_channels) != 9 or int(unet.config.out_channels) != 4:
        raise ValueError("Expected a 9-input / 4-output SD inpainting UNet")
    controlnet = controlnet_class.from_unet(
        unet, conditioning_channels=len(CONDITION_ORDER), load_weights_from_unet=True
    )
    old = controlnet.conv_in
    if old.in_channels != 9 or old.groups != 1:
        raise ValueError("Unexpected ControlNet input convolution during 9-to-4 adaptation")
    replacement = nn.Conv2d(
        4, old.out_channels, old.kernel_size, stride=old.stride,
        padding=old.padding, dilation=old.dilation, bias=old.bias is not None,
        padding_mode=old.padding_mode,
    ).to(device=old.weight.device, dtype=old.weight.dtype)
    with torch.no_grad():
        replacement.weight.copy_(old.weight[:, :4])
        if old.bias is not None:
            replacement.bias.copy_(old.bias)
    controlnet.conv_in = replacement
    controlnet.register_to_config(in_channels=4, conditioning_channels=len(CONDITION_ORDER))
    return controlnet


class SDGenerator(nn.Module):
    """Trainable adapter plus frozen external SD components.

    Only ControlNet is registered as a child module. Consequently the standard
    nn.Module state_dict contains the adapter and small provenance metadata, not
    redundant copies of the external VAE/text/UNet weights. ``_apply`` and ``train``
    explicitly manage the frozen components so normal module operations still work.
    """

    def __init__(self, controlnet, vae, text_encoder, tokenizer, unet, settings):
        super().__init__()
        self.controlnet = controlnet
        object.__setattr__(self, "components", SimpleNamespace(
            vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet
        ))
        self.settings = dict(settings)
        self._embedding_cache = {}
        self._checkpoint_metadata = None
        self.training_row_summary = None
        resolved = getattr(unet.config, "_commit_hash", None) or getattr(unet, "_commit_hash", None)
        self.resolved_commit_hash = str(resolved) if resolved else "unknown"
        for module in (vae, text_encoder, unet):
            module.eval().requires_grad_(False)
        self.latent_scale = float(vae.config.scaling_factor)
        self.downsample_factor = 2 ** (len(vae.config.block_out_channels) - 1)
        if int(getattr(vae.config, "latent_channels", 4)) != 4:
            raise ValueError("This backend requires four-channel SD 1.5 VAE latents")

    @property
    def device(self):
        return next(self.controlnet.parameters()).device

    @property
    def base_dtype(self):
        return next(self.components.unet.parameters()).dtype

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        for name in ("vae", "text_encoder", "unet"):
            getattr(self.components, name)._apply(fn)
        self._embedding_cache.clear()
        return self

    def train(self, mode=True):
        super().train(mode)
        for name in ("vae", "text_encoder", "unet"):
            getattr(self.components, name).eval()
        return self

    def get_extra_state(self):
        return {
            "format_version": 1,
            "backend": "sd15_controlnet",
            "base_model_id": self.settings["model_id"],
            "revision": self.settings["revision"],
            "resolved_commit_hash": self.resolved_commit_hash,
            "condition_order": list(CONDITION_ORDER),
            "class_order": list(CLASSES),
            "prompt_map": dict(self.settings["prompt_map"]),
            "negative_prompt": self.settings["negative_prompt"],
            "controlnet_in_channels": 4,
            "inpainting_unet_in_channels": 9,
            "training_rows": self.training_row_summary,
        }

    def set_extra_state(self, state):
        if not isinstance(state, dict) or state.get("backend") != "sd15_controlnet":
            raise ValueError("Not an SD 1.5 ControlNet adapter checkpoint")
        current = self.get_extra_state()
        for key in (
            "format_version", "base_model_id", "revision", "condition_order", "class_order",
            "prompt_map", "negative_prompt", "controlnet_in_channels", "inpainting_unet_in_channels",
        ):
            if state.get(key) != current[key]:
                raise ValueError(f"SD checkpoint {key} does not match the requested base model / conditions")
        previous = state.get("resolved_commit_hash", "unknown")
        actual = current["resolved_commit_hash"]
        if previous != "unknown" and actual != "unknown" and previous != actual:
            raise ValueError("The resolved SD base-model commit differs from the adapter checkpoint")
        if previous != actual and "unknown" in (previous, actual):
            warnings.warn(
                "An SD base-model commit is unknown; identical external weights could not be verified.",
                RuntimeWarning,
            )
        self._checkpoint_metadata = state
        self.training_row_summary = state.get("training_rows")

    def amp_context(self):
        dtype = getattr(torch, self.settings["dtype"])
        if self.device.type == "cuda" and dtype != torch.float32:
            return torch.autocast("cuda", dtype=dtype)
        return nullcontext()

    @torch.no_grad()
    def encode(self, normalized_rgb, *, sample=False):
        """Encode [-1,1] RGB; use posterior mode for the masked condition."""
        vae = self.components.vae
        dtype = next(vae.parameters()).dtype
        pieces = []
        for chunk in normalized_rgb.split(self.settings["vae_chunk_size"]):
            posterior = vae.encode(chunk.to(dtype=dtype)).latent_dist
            latent = posterior.sample() if sample else posterior.mode()
            pieces.append(latent * self.latent_scale)
        return torch.cat(pieces).to(dtype=self.base_dtype)

    def decode(self, latents):
        """Decode with autograd: frozen VAE weights must not cut adapter gradients."""
        vae = self.components.vae
        dtype = next(vae.parameters()).dtype

        def one(z):
            return vae.decode(z.to(dtype=dtype) / self.latent_scale).sample

        pieces = []
        for chunk in latents.split(self.settings["vae_chunk_size"]):
            if self.training and self.settings["gradient_checkpointing"] and chunk.requires_grad:
                rgb = gradient_checkpoint(one, chunk, use_reentrant=False)
            else:
                rgb = one(chunk)
            pieces.append((rgb.float() + 1) / 2)
        return torch.cat(pieces)

    @torch.no_grad()
    def text_embeddings(self, labels, *, negative=False):
        prompts = []
        for label in labels.detach().cpu().tolist():
            key = CLASSES[int(label)]
            if key not in self.settings["prompt_map"]:
                raise ValueError(f"No SD prompt is configured for class {key}")
            prompts.append(self.settings["negative_prompt"] if negative else self.settings["prompt_map"][key])
        encoded = []
        for prompt in prompts:
            if prompt not in self._embedding_cache:
                tokenizer = self.components.tokenizer
                tokens = tokenizer(
                    [prompt], padding="max_length", max_length=tokenizer.model_max_length,
                    truncation=True, return_tensors="pt",
                )
                input_ids = tokens.input_ids.to(self.device)
                kwargs = {}
                if getattr(self.components.text_encoder.config, "use_attention_mask", False):
                    kwargs["attention_mask"] = tokens.attention_mask.to(self.device)
                embedding = self.components.text_encoder(input_ids, **kwargs)[0]
                self._embedding_cache[prompt] = embedding.detach().to(dtype=self.base_dtype)
            encoded.append(self._embedding_cache[prompt])
        return torch.cat(encoded)

    def forward(self, noisy, timesteps, context_latents, latent_mask, controls, embeddings):
        if noisy.shape[1] != 4 or context_latents.shape != noisy.shape:
            raise ValueError("SD noise and masked-image conditions must be matching four-channel latents")
        if controls.shape[1] != len(CONDITION_ORDER):
            raise ValueError("ControlNet requires [mask, soft, edge, contour, wire] in that order")
        with self.amp_context():
            down, mid = self.controlnet(
                noisy.float(), timesteps, encoder_hidden_states=embeddings.float(),
                controlnet_cond=controls.float(),
                conditioning_scale=float(self.settings["controlnet_conditioning_scale"]),
                return_dict=False,
            )
            combined = torch.cat((noisy, latent_mask, context_latents), dim=1).to(self.base_dtype)
            down = tuple(item.to(self.base_dtype) for item in down)
            mid = mid.to(self.base_dtype)

            def denoise(inp, text, *residuals):
                return self.components.unet(
                    inp, timesteps, encoder_hidden_states=text,
                    down_block_additional_residuals=residuals[:-1],
                    mid_block_additional_residual=residuals[-1], return_dict=False,
                )[0]

            if self.training and self.settings["gradient_checkpointing"]:
                result = gradient_checkpoint(
                    denoise, combined, embeddings.to(self.base_dtype), *down, mid,
                    use_reentrant=False,
                )
            else:
                result = denoise(combined, embeddings.to(self.base_dtype), *down, mid)
        return result.float()


class SDDiffusion:
    """Latent-space denoising objective and DDIM / classifier-free-guided sampler."""

    def __init__(self, noise_scheduler, inference_scheduler):
        self.noise_scheduler = noise_scheduler
        self.scheduler = inference_scheduler
        if noise_scheduler.config.prediction_type != "epsilon":
            raise ValueError("This SD 1.5 backend currently requires epsilon prediction")
        # Default to the part of the schedule where signal power is at least noise power.
        low_noise = torch.where(noise_scheduler.alphas_cumprod >= 0.5)[0]
        self.default_aux_cutoff = int(low_noise[-1]) if low_noise.numel() else None

    @staticmethod
    def effective_geometry(geo, level):
        if level != 0:
            return geo
        # An all-one mask makes the full crop available for editing at G0.
        return {**geo, "mask": torch.ones_like(geo["mask"]), "soft": torch.ones_like(geo["soft"])}

    @staticmethod
    def prepare(model, x, geo, detector, level, *, reconstruction=False):
        if x.ndim != 4 or x.shape[1] != 3 or any(d % model.downsample_factor for d in x.shape[-2:]):
            raise ValueError("SD input must be Bx3xHxW with H,W divisible by the VAE downsampling factor")
        if level >= 2 and detector is None:
            raise ValueError("Structural SD variants require a fitted differentiable structural detector")
        # The context is explicitly erased before VAE encoding. It never contains
        # the clean ground-truth pixels from the inpainted region.
        context, control, source_edge, target_edge = conditions(x, geo, detector, level, reconstruction=reconstruction)
        context_latents = model.encode(context, sample=False)
        latent_mask = F.interpolate(geo["mask"], context_latents.shape[-2:], mode="nearest")
        return context_latents, latent_mask, control, source_edge, target_edge

    def objective(self, model, x, labels, geo, baseline, detector, rivals, level, cfg):
        minimum_level = {"diff": 0, "def": 1, "bg": 1, "edge": 2, "skel": 2, "cls": 3, "div": 3}
        weights = {name: float(cfg["loss_weights"].get(name, 0)) for name in minimum_level}
        if any(not math.isfinite(value) or value < 0 for value in weights.values()):
            raise ValueError("SD loss weights must be finite and nonnegative")
        active = {name for name, first in minimum_level.items() if level >= first and weights[name] > 0}
        if not active:
            raise ValueError("At least one SD loss must have positive weight at the selected level")
        geo = self.effective_geometry(geo, level)
        # Even a diffusion-only structural baseline requires the source detector
        # in prepare(), because its output remains a ControlNet condition.
        context, latent_mask, control, source_edge, target_edge = self.prepare(
            model, x, geo, detector, level, reconstruction=True
        )
        clean = model.encode(x * 2 - 1, sample=True).float()
        noise = torch.randn_like(clean)
        steps = self.noise_scheduler.config.num_train_timesteps
        cutoff = cfg.get("sd", {}).get("aux_max_timestep")
        if cutoff is None:
            cutoff = self.default_aux_cutoff
        if active - {"diff"} and (cutoff is None or not 0 <= cutoff < steps):
            raise ValueError("sd.aux_max_timestep must fall within the training noise schedule")
        timestep_count = steps if "diff" in active else cutoff + 1
        t = torch.randint(timestep_count, (len(x),), device=x.device)
        noisy = self.noise_scheduler.add_noise(clean, noise, t)
        text = model.text_embeddings(labels)
        if model.settings["text_dropout"]:
            empty = model.text_embeddings(labels, negative=True)
            drop = torch.rand((len(x), 1, 1), device=x.device) < model.settings["text_dropout"]
            text = torch.where(drop, empty, text)
        pred = model(noisy, t, context, latent_mask, control, text)
        soft = geo["soft"]
        terms = {}
        if "diff" in active:
            latent_soft = F.interpolate(soft, clean.shape[-2:], mode="area")
            weight = 1 + cfg["mask_weight"] * latent_soft if level >= 1 else 1
            terms["diff"] = ((noise - pred) * weight).square().mean()
        # No VAE decoding or generated-image predictor forward is needed for a
        # diffusion-only objective. Omitting zero-weight terms also avoids 0*NaN.
        if active - {"diff"}:
            selected = t <= cutoff
            if not selected.any():
                return weights["diff"] * terms["diff"], {"diff": float(terms["diff"].detach())}
            ab = self.noise_scheduler.alphas_cumprod.to(x.device)[t[selected]].float()[:, None, None, None]
            estimate = (noisy[selected] - (1 - ab).sqrt() * pred[selected]) / ab.sqrt().clamp_min(1e-8)
            raw = model.decode(estimate)
            rgb = raw.clamp(0, 1)
            x, labels, soft = x[selected], labels[selected], soft[selected]
            mask = geo["mask"][selected]
            source_edge, target_edge = source_edge[selected], target_edge[selected]
        if "def" in active:
            terms["def"] = region_l1(raw, x, mask).mean()
        if "bg" in active:
            terms["bg"] = region_l1(raw, x, 1 - soft).mean() + cfg["ssim_weight"] * (
                1 - ssim((1 - soft) * rgb, (1 - soft) * x)
            )
        if active & {"edge", "skel"}:
            edge, wire = detector(rgb)
        if "edge" in active:
            terms["edge"] = (
                region_l1(edge, source_edge, 1 - soft)
                + cfg["inside_edge_weight"] * region_l1(edge, target_edge, soft)
            ).mean()
        if "skel" in active:
            terms["skel"] = (region_l1(wire, control[selected, 4:5], soft) * (labels == LOOSE)).mean()
        if active & {"cls", "div"}:
            if baseline is None:
                raise ValueError("Enabled SD classification / diversity losses require a frozen feedback classifier")
            logits, features = baseline(blend(rgb, x, soft))
        if "cls" in active:
            terms["cls"] = margin_loss(logits, labels, rivals, cfg["margin"])
        if "div" in active:
            terms["div"] = diversity_loss(features, cfg["diversity_sigma"], labels)
        loss = sum(weights[name] * value for name, value in terms.items())
        return loss, {name: float(value.detach()) for name, value in terms.items()}

    @torch.no_grad()
    def sample(self, model, x, labels, geo, detector, level, cfg, *, return_raw=False):
        model.eval()
        geo = self.effective_geometry(geo, level)
        context, latent_mask, control, _, _ = self.prepare(model, x, geo, detector, level)
        nsteps = int(cfg["sampling_steps"])
        strength = float(cfg.get("edit_strength", 1.0))
        if not 0 < strength <= 1 or not 1 <= nsteps <= self.scheduler.config.num_train_timesteps:
            raise ValueError("Invalid SD edit strength or number of DDIM sampling steps")
        self.scheduler.set_timesteps(nsteps, device=x.device)
        # Match the scheduler's discrete grid. Strength 1 uses all configured steps.
        used = max(1, min(nsteps, int(nsteps * strength)))
        timesteps = self.scheduler.timesteps[nsteps - used:]
        source = model.encode(x * 2 - 1, sample=False).float()
        noise = torch.randn_like(source)
        z = noise * self.scheduler.init_noise_sigma
        if strength < 1:
            z = self.scheduler.add_noise(source, noise, timesteps[:1].repeat(len(x)))
        text = model.text_embeddings(labels)
        guidance = float(model.settings["guidance_scale"])
        do_cfg = guidance > 1
        if do_cfg:
            text = torch.cat((model.text_embeddings(labels, negative=True), text))
            context = torch.cat((context, context))
            latent_mask = torch.cat((latent_mask, latent_mask))
            control = torch.cat((control, control))
        # Exact identity is enforced in pixel space after VAE decoding; a VAE is
        # lossy, so latent blending alone would not preserve unedited pixels.
        for timestep in timesteps:
            model_input = torch.cat((z, z)) if do_cfg else z
            model_input = self.scheduler.scale_model_input(model_input, timestep)
            prediction = model(model_input, timestep, context, latent_mask, control, text)
            if do_cfg:
                unconditional, conditional = prediction.chunk(2)
                prediction = unconditional + guidance * (conditional - unconditional)
            z = self.scheduler.step(
                prediction, timestep, z, eta=float(cfg.get("sampling_eta", 0.0)), return_dict=False
            )[0]
        raw = model.decode(z).clamp(0, 1)
        candidate = blend(raw, x, geo["soft"]).clamp(0, 1)
        return (candidate, raw) if return_raw else candidate


def load_sd_generator(cfg, device, checkpoint=None):
    """Load external base components and an optional local adapter state_dict.

    ``checkpoint`` may be a path or a state_dict returned by SDGenerator. Large
    weights are never downloaded by importing this module or by its unit tests.
    """
    try:
        from diffusers import AutoencoderKL, ControlNetModel, DDIMScheduler, DDPMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer
    except ImportError as exc:
        raise ImportError("The SD backend needs requirements-sd.txt; the pixel demo does not.") from exc
    settings = sd_settings(cfg)
    device = torch.device(device)
    dtype = getattr(torch, settings["dtype"])
    if device.type == "cpu" and dtype != torch.float32:
        raise ValueError("Use sd.dtype=float32 for CPU execution")
    common = {"local_files_only": bool(settings["local_files_only"])}
    if settings["revision"] is not None:
        common["revision"] = settings["revision"]
    identifier = settings["model_id"]
    tokenizer = CLIPTokenizer.from_pretrained(identifier, subfolder="tokenizer", **common)
    text_encoder = CLIPTextModel.from_pretrained(identifier, subfolder="text_encoder", torch_dtype=dtype, **common)
    vae = AutoencoderKL.from_pretrained(identifier, subfolder="vae", torch_dtype=torch.float32, **common)
    unet = UNet2DConditionModel.from_pretrained(identifier, subfolder="unet", torch_dtype=dtype, **common)
    if getattr(unet.config, "cross_attention_dim", 768) != 768:
        raise ValueError("Expected SD 1.x (768-dimensional text conditioning), not SD2/SDXL")
    controlnet = initialize_controlnet(unet, ControlNetModel).float()
    if settings["gradient_checkpointing"]:
        controlnet.enable_gradient_checkpointing()
    # Keep VAE FP32 for stable pixel-space auxiliary losses. The trainable
    # adapter is FP32, with optional CUDA autocast around its forward pass.
    for component in (vae, text_encoder, unet, controlnet):
        component.to(device)
    model = SDGenerator(controlnet, vae, text_encoder, tokenizer, unet, settings)
    train_scheduler = DDPMScheduler.from_pretrained(identifier, subfolder="scheduler", **common)
    inference_scheduler = DDIMScheduler.from_config(train_scheduler.config, clip_sample=False)
    process = SDDiffusion(train_scheduler, inference_scheduler)
    if checkpoint is not None:
        state = torch.load(Path(checkpoint), map_location="cpu", weights_only=True) if isinstance(checkpoint, (str, Path)) else checkpoint
        model.load_state_dict(state, strict=True)
    model.eval()
    return model, process


def fit_sd_generator(rows, baseline, detector, rivals, level, cfg, device, rng):
    """Train ControlNet on real normal/fault images, using the legacy public API."""
    # Lazy imports avoid a circular dependency when training.py dispatches here.
    from .training import generator_batches, generator_training_rows

    settings = sd_settings(cfg)
    real, training_rows = generator_training_rows(rows, settings["train_targets"], level)
    model, process = load_sd_generator(cfg, device)
    model.training_row_summary = training_rows
    model.train().requires_grad_(True)
    # requires_grad_ above touches only the registered adapter; frozen external
    # components remain frozen while still propagating gradients to their inputs.
    optimizer = torch.optim.AdamW(model.controlnet.parameters(), lr=cfg["generator_lr"])
    use_scaler = model.device.type == "cuda" and settings["dtype"] == "float16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    rival_mask = torch.as_tensor(rivals, dtype=torch.bool, device=device)
    history = []
    accumulation = settings["gradient_accumulation_steps"]
    batches = generator_batches(real, cfg, rng, device, level)
    for step in range(int(cfg["generator_steps"])):
        optimizer.zero_grad(set_to_none=True)
        sums, totals = {}, []
        for _ in range(accumulation):
            x, labels, geo = next(batches)
            loss, terms = process.objective(
                model, x, labels, geo, baseline, detector, rival_mask, level, cfg
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite SD generator loss at update {step + 1}")
            scaler.scale(loss / accumulation).backward()
            totals.append(float(loss.detach()))
            for key, value in terms.items():
                sums[key] = sums.get(key, 0.0) + value / accumulation
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.controlnet.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        record = {"step": step + 1, "total": sum(totals) / len(totals), **sums}
        if step == 0:
            record["training_rows"] = training_rows
            if level >= 1 and any(w for name, w in cfg["loss_weights"].items() if name != "diff"):
                cutoff = settings["aux_max_timestep"]
                record["aux_max_timestep"] = process.default_aux_cutoff if cutoff is None else cutoff
        history.append(record)
    model.eval().requires_grad_(False)
    return model, process, history
