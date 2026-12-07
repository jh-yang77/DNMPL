"""DNMPL model and trainer for the ImageNet-1K main experiment."""

from __future__ import annotations

import copy
import datetime
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.optim import build_lr_scheduler, build_optimizer
from dassl.utils import load_pretrained_weights
from torch.autograd import Function
from torch.cuda.amp import GradScaler, autocast

from clip import clip
from clip.simple_tokenizer import SimpleTokenizer


_tokenizer = SimpleTokenizer()


class _StopTraining(Exception):
    """Raised after the selected deviation checkpoint has been saved."""


class GradientReversal(Function):
    """Identity in the forward pass and sign reversal in the backward pass."""

    @staticmethod
    def forward(ctx, inputs, strength):
        ctx.strength = strength
        return inputs.view_as(inputs)

    @staticmethod
    def backward(ctx, gradients):
        return gradients.neg() * ctx.strength, None


def grad_reverse(inputs, strength=1.0):
    return GradientReversal.apply(inputs, strength)


def load_clip_models(cfg):
    """Load the MaPLe-compatible CLIP model and a frozen vanilla CLIP copy."""
    if cfg.MODEL.BACKBONE.NAME != "ViT-B/16":
        raise ValueError("The released main experiment supports CLIP ViT-B/16 only")

    model_path = clip._download(clip._MODELS[cfg.MODEL.BACKBONE.NAME])
    try:
        archived = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = archived.state_dict()
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    method_cfg = cfg.TRAINER.DNMPL
    prompt_design = {
        "trainer": "MaPLe",
        "vision_depth": 0,
        "language_depth": 0,
        "vision_ctx": 0,
        "language_ctx": 0,
        "maple_length": method_cfg.N_CTX,
    }
    clean_design = {
        "trainer": "CoOp",
        "vision_depth": 0,
        "language_depth": 0,
        "vision_ctx": 0,
        "language_ctx": 0,
        "maple_length": 0,
    }
    return (
        clip.build_model(state_dict, prompt_design),
        clip.build_model(state_dict, clean_design),
    )


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts, deep_prompts):
        features = prompts + self.positional_embedding.type(self.dtype)
        features = features.permute(1, 0, 2)
        features = self.transformer([features, deep_prompts, 0])[0]
        features = self.ln_final(features.permute(1, 0, 2)).type(self.dtype)
        end_positions = tokenized_prompts.argmax(dim=-1)
        return features[torch.arange(features.shape[0]), end_positions] @ self.text_projection


def _clone_layers(layer, count):
    return nn.ModuleList([copy.deepcopy(layer) for _ in range(count)])


class MultiModalPromptLearner(nn.Module):
    """Shared text prompts with positive and negative visual mappings."""

    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        method_cfg = cfg.TRAINER.DNMPL
        n_classes = len(classnames)
        n_context = method_cfg.N_CTX
        context_init = method_cfg.CTX_INIT
        dtype = clip_model.dtype
        context_dim = clip_model.ln_final.weight.shape[0]

        if method_cfg.PROMPT_DEPTH < 1:
            raise ValueError("PROMPT_DEPTH must be at least one")
        if cfg.INPUT.SIZE[0] != clip_model.visual.input_resolution:
            raise ValueError("Input size must match the CLIP visual encoder")
        visual_width = getattr(clip_model.visual.conv1, "out_channels", None)
        if context_dim != 512 or visual_width != 768:
            raise ValueError("Prompt dimensions are defined for CLIP ViT-B/16")

        self.prompt_depth = method_cfg.PROMPT_DEPTH
        if context_init and n_context <= 4:
            context_init = context_init.replace("_", " ")
            tokens = clip.tokenize(context_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(tokens).type(dtype)
            context = embedding[0, 1 : 1 + n_context]
            prompt_prefix = context_init
        else:
            context = torch.empty(n_context, context_dim, dtype=dtype)
            nn.init.normal_(context, std=0.02)
            prompt_prefix = " ".join(["X"] * n_context)

        # Attribute names are kept checkpoint-compatible with the training runs.
        self.ctx = nn.Parameter(context)
        self.compound_prompts_text = nn.ParameterList(
            [
                nn.Parameter(torch.empty(n_context, 512, dtype=dtype))
                for _ in range(self.prompt_depth - 1)
            ]
        )
        for parameter in self.compound_prompts_text:
            nn.init.normal_(parameter, std=0.02)

        # Preserve the released initialization order for reproducible seeds.
        self.proj_pos = nn.Linear(context_dim, 768).to(dtype=dtype)
        positive_prototype = nn.Linear(context_dim, 768).to(dtype=dtype)
        self.compound_prompt_projections_pos = _clone_layers(
            positive_prototype, self.prompt_depth - 1
        )
        self.proj_neg = nn.Linear(context_dim, 768).to(dtype=dtype)
        negative_prototype = nn.Linear(context_dim, 768).to(dtype=dtype)
        self.compound_prompt_projections_neg = _clone_layers(
            negative_prototype, self.prompt_depth - 1
        )

        clean_names = [name.replace("_", " ") for name in classnames]
        prompts = [f"{prompt_prefix} {name}." for name in clean_names]
        tokenized = torch.cat([clip.tokenize(prompt) for prompt in prompts])
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized).type(dtype)

        self.register_buffer("token_prefix", embedding[:, :1])
        self.register_buffer("token_suffix", embedding[:, 1 + n_context :])
        self.tokenized_prompts = tokenized
        self.n_cls = n_classes
        self.n_ctx = n_context

    def initialize_negative_from_positive(self):
        """Start the negative visual branch from the learned positive branch."""
        with torch.no_grad():
            self.proj_neg.load_state_dict(self.proj_pos.state_dict())
            for positive, negative in zip(
                self.compound_prompt_projections_pos,
                self.compound_prompt_projections_neg,
            ):
                negative.load_state_dict(positive.state_dict())

    def set_shared_grad(self, enabled):
        self.ctx.requires_grad_(enabled)
        for parameter in self.compound_prompts_text:
            parameter.requires_grad_(enabled)

    def set_positive_grad(self, enabled):
        for parameter in self.proj_pos.parameters():
            parameter.requires_grad_(enabled)
        for parameter in self.compound_prompt_projections_pos.parameters():
            parameter.requires_grad_(enabled)

    def set_negative_grad(self, enabled, freeze_shallow=False):
        for parameter in self.proj_neg.parameters():
            parameter.requires_grad_(enabled and not freeze_shallow)
        for parameter in self.compound_prompt_projections_neg.parameters():
            parameter.requires_grad_(enabled)

    def _text_prompts(self):
        context = self.ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
        return torch.cat([self.token_prefix, context, self.token_suffix], dim=1)

    def _visual_prompts(self, shallow_projection, deep_projections):
        shallow = shallow_projection(self.ctx)
        deep = [
            projection(self.compound_prompts_text[index])
            for index, projection in enumerate(deep_projections)
        ]
        return shallow, deep

    def forward_positive(self):
        shallow, deep = self._visual_prompts(
            self.proj_pos, self.compound_prompt_projections_pos
        )
        return self._text_prompts(), self.compound_prompts_text, shallow, deep

    def forward(self):
        positive_shallow, positive_deep = self._visual_prompts(
            self.proj_pos, self.compound_prompt_projections_pos
        )
        negative_shallow, negative_deep = self._visual_prompts(
            self.proj_neg, self.compound_prompt_projections_neg
        )
        return (
            self._text_prompts(),
            self.compound_prompts_text,
            positive_shallow,
            positive_deep,
            negative_shallow,
            negative_deep,
        )


class DNMPLModel(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.prompt_learner = MultiModalPromptLearner(cfg, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype

    def _encode_text(self, prompts, deep_text):
        features = self.text_encoder(prompts, self.tokenized_prompts, deep_text)
        return F.normalize(features, dim=-1)

    def forward(self, images, return_features=False, grl_alpha=1.0):
        (
            prompts,
            deep_text,
            positive_shallow,
            positive_deep,
            negative_shallow,
            negative_deep,
        ) = self.prompt_learner()
        text_features = self._encode_text(prompts, deep_text)
        scale = self.logit_scale.exp()

        positive_features = F.normalize(
            self.image_encoder(images.type(self.dtype), positive_shallow, positive_deep),
            dim=-1,
        )
        negative_raw = self.image_encoder(
            images.type(self.dtype), negative_shallow, negative_deep
        )
        negative_features = F.normalize(negative_raw, dim=-1)
        negative_reversed = F.normalize(grad_reverse(negative_raw, grl_alpha), dim=-1)

        positive_logits = scale * positive_features @ text_features.t()
        negative_logits = scale * negative_reversed @ text_features.t()
        if return_features:
            return (
                positive_logits,
                negative_logits,
                positive_features,
                negative_features,
                text_features,
            )
        return positive_logits, negative_logits

    def forward_positive(self, images):
        prompts, deep_text, shallow, deep = self.prompt_learner.forward_positive()
        text_features = self._encode_text(prompts, deep_text)
        image_features = F.normalize(
            self.image_encoder(images.type(self.dtype), shallow, deep), dim=-1
        )
        return self.logit_scale.exp() * image_features @ text_features.t()


@TRAINER_REGISTRY.register()
class DNMPL(TrainerX):
    """Two-stage DNMPL training with deviation-based model selection."""

    def check_cfg(self, cfg):
        if cfg.TRAINER.DNMPL.PREC not in {"fp16", "fp32", "amp"}:
            raise ValueError("PREC must be fp16, fp32, or amp")

    def build_model(self):
        cfg = self.cfg
        method_cfg = cfg.TRAINER.DNMPL
        clip_model, clean_clip_model = load_clip_models(cfg)
        if method_cfg.PREC in {"fp32", "amp"}:
            clip_model.float()
            clean_clip_model.float()

        self.classnames = self.dm.dataset.classnames
        self.model = DNMPLModel(cfg, self.classnames, clip_model)
        self.clean_clip_model = clean_clip_model.to(self.device).eval()
        for parameter in self.clean_clip_model.parameters():
            parameter.requires_grad_(False)

        # Only prompt parameters are trainable; branch-specific freezing is
        # applied at the start of every optimization step.
        for name, parameter in self.model.named_parameters():
            parameter.requires_grad_("prompt_learner" in name or "VPT" in name)
        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)
        self.optim = build_optimizer(self.model, cfg.OPTIM)
        positive_optim_cfg = cfg.OPTIM.clone()
        positive_optim_cfg.defrost()
        positive_optim_cfg.MAX_EPOCH = method_cfg.POS_LR_SCHED_EPOCHS
        positive_optim_cfg.freeze()
        self.sched = build_lr_scheduler(self.optim, positive_optim_cfg)
        self.register_model("DNMPL", self.model, self.optim, self.sched)

        self.scaler = GradScaler() if method_cfg.PREC == "amp" else None
        self.positive_epochs = int(method_cfg.POS_EPOCHS)
        self.deviation_threshold = float(method_cfg.DEVIATION_THRESHOLD)
        self.negative_stage_started = False
        self.selected_checkpoint_saved = False
        self.stop_requested = False
        self.last_deviation = None
        self.planned_max_epoch = self.max_epoch
        self.extension_active = False
        self.frozen_negative_lr = None

    def _phase(self):
        return "positive" if self.epoch < self.positive_epochs else "negative"

    def _start_negative_stage(self):
        if self.negative_stage_started:
            return
        self.save_model(
            self.positive_epochs - 1,
            self.cfg.OUTPUT_DIR,
            model_name="checkpoint_positive_stage",
        )
        self.model.prompt_learner.initialize_negative_from_positive()
        self._set_negative_lr(self.epoch)
        self.negative_stage_started = True
        print("Entered negative visual training stage")

    def _configure_trainable_parameters(self, phase):
        prompts = self.model.prompt_learner
        if phase == "positive":
            prompts.set_shared_grad(True)
            prompts.set_positive_grad(True)
            prompts.set_negative_grad(False)
        else:
            self._start_negative_stage()
            prompts.set_shared_grad(False)
            prompts.set_positive_grad(False)
            prompts.set_negative_grad(
                True, freeze_shallow=self.cfg.TRAINER.DNMPL.NEG_FREEZE_SHALLOW
            )

    def _set_negative_lr(self, epoch):
        """Apply the released warm-up/cosine schedule to the negative stage."""
        method_cfg = self.cfg.TRAINER.DNMPL
        negative_total = max(1, self.planned_max_epoch - self.positive_epochs)
        negative_epoch = max(0, epoch - self.positive_epochs)
        warmup = max(1, int(method_cfg.NEG_LR_WARMUP_EPOCHS))

        if negative_epoch < warmup:
            if warmup == 1:
                learning_rate = float(method_cfg.NEG_LR_PEAK)
            else:
                fraction = negative_epoch / float(warmup - 1)
                learning_rate = float(method_cfg.NEG_LR_START) + fraction * (
                    float(method_cfg.NEG_LR_PEAK) - float(method_cfg.NEG_LR_START)
                )
        else:
            decay_epochs = max(1, negative_total - warmup)
            decay_step = min(max(0, negative_epoch - warmup), decay_epochs)
            fraction = decay_step / float(decay_epochs)
            cosine = 0.5 * (1.0 + math.cos(math.pi * fraction))
            learning_rate = float(method_cfg.NEG_LR_END) + cosine * (
                float(method_cfg.NEG_LR_PEAK) - float(method_cfg.NEG_LR_END)
            )

        for group in self.optim.param_groups:
            group["lr"] = learning_rate

    def _gradient_reversal_strength(self, phase):
        if phase == "positive":
            return 0.0
        warmup = int(self.cfg.TRAINER.DNMPL.NEG_ALPHA_WARMUP_EPOCHS)
        maximum = float(self.cfg.TRAINER.DNMPL.ALPHA)
        if warmup <= 0:
            return maximum
        negative_epoch = self.epoch - self.positive_epochs + 1
        return maximum * min(1.0, negative_epoch / float(warmup))

    def _measure_deviation(self, positive_features, negative_features):
        positive = F.normalize(positive_features.detach().float(), dim=-1)
        negative = F.normalize(negative_features.detach().float(), dim=-1)
        deviation = 1.0 - F.cosine_similarity(positive, negative, dim=-1).mean()
        self.last_deviation = float(deviation.item())
        return deviation

    def _save_selected_checkpoint_if_ready(self):
        if self.selected_checkpoint_saved or self.last_deviation is None:
            return
        if self.last_deviation < self.deviation_threshold:
            return
        self.save_model(
            self.epoch,
            self.cfg.OUTPUT_DIR,
            model_name="checkpoint_selected",
        )
        self.selected_checkpoint_saved = True
        self.stop_requested = True
        print(
            "Saved selected checkpoint at feature deviation "
            f"{self.last_deviation:.6f}"
        )

    def _extend_until_selected(self):
        if self.selected_checkpoint_saved or self._phase() != "negative":
            return
        if self.epoch + 1 < self.planned_max_epoch:
            return
        if not self.extension_active:
            self.extension_active = True
            self.frozen_negative_lr = float(self.optim.param_groups[0]["lr"])
            print("Extending negative training until the deviation threshold is reached")
        self.max_epoch += 1

    def update_lr(self, names=None):
        if self._phase() == "negative":
            if self.extension_active:
                for group in self.optim.param_groups:
                    group["lr"] = self.frozen_negative_lr
            else:
                self._set_negative_lr(self.epoch + 1)
            return
        super().update_lr(names)

    def train(self):
        self.before_train()
        self.planned_max_epoch = self.max_epoch
        self.epoch = self.start_epoch
        try:
            while self.epoch < self.max_epoch:
                self.before_epoch()
                self.run_epoch()
                self.after_epoch()
                self._extend_until_selected()
                self.epoch += 1
        except _StopTraining:
            print("Training stopped after selecting the main checkpoint")
        self.after_train()

    def after_train(self):
        elapsed = str(datetime.timedelta(seconds=round(time.time() - self.time_start)))
        print(f"Training finished in {elapsed}")
        self.close_writer()

    def after_epoch(self):
        # Model selection is deviation-based rather than epoch-based; generic
        # end-of-epoch testing/checkpointing would only add unrelated work.
        pass

    def forward_backward(self, batch):
        images, labels = self.parse_batch_train(batch)
        phase = self._phase()
        self._configure_trainable_parameters(phase)
        reversal_strength = self._gradient_reversal_strength(phase)

        def compute_loss():
            positive_logits, negative_logits, positive_features, negative_features, _ = (
                self.model(images, return_features=True, grl_alpha=reversal_strength)
            )
            if phase == "positive":
                return F.cross_entropy(positive_logits, labels), None
            deviation = self._measure_deviation(positive_features, negative_features)
            return F.cross_entropy(negative_logits, labels), deviation

        if self.cfg.TRAINER.DNMPL.PREC == "amp":
            with autocast():
                loss, deviation = compute_loss()
            if phase == "negative":
                # Selection is based on the current (pre-update) visual state.
                self._save_selected_checkpoint_if_ready()
            self.optim.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optim)
            self.scaler.update()
        else:
            loss, deviation = compute_loss()
            if phase == "negative":
                self._save_selected_checkpoint_if_ready()
            self.optim.zero_grad()
            loss.backward()
            self.optim.step()

        if phase == "negative":
            if self.stop_requested:
                raise _StopTraining

        if self.batch_idx + 1 == self.num_batches:
            self.update_lr()

        summary = {"loss": float(loss.item())}
        if deviation is not None:
            summary["feature_deviation"] = float(deviation.item())
        return summary

    def parse_batch_train(self, batch):
        images = batch.get("img", batch.get("img1"))
        if images is None:
            raise KeyError("Training batch has no image tensor")
        return images.to(self.device), batch["label"].to(self.device)
