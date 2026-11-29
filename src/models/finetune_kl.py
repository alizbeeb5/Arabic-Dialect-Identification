"""E11-FT model: AraBEST Layer 20 mean pooling with the E11 variational head.

The frozen and fine-tuned arms share this module, so the only difference between them
is whether the encoder parameters train. See experiments/specs/E11-FT.md.
"""
import torch
from torch import nn
from torch.nn import functional as F

from src.models import acoustic_encoder as ae

LOGVAR_RANGE = (-12.0, 8.0)


class VariationalDialectHead(nn.Module):
    """E11 / E11-replication head. Construction order is kept so a seed gives the same init."""

    def __init__(self, width=848, latent_dim=128, num_labels=20):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Linear(256, latent_dim))
        self.classifier = nn.Linear(latent_dim, num_labels)
        self.logvar = nn.Linear(256, latent_dim)

    def posterior(self, x):
        hidden = self.project[1](self.project[0](x))
        return self.project[2](hidden), self.logvar(hidden).clamp(*LOGVAR_RANGE)

    def forward(self, x):
        """Evaluation logits from the posterior mean."""
        return self.classifier(self.posterior(x)[0])


def diagonal_kl(mean, logvar):
    """KL(N(mean, exp(logvar)) || N(0, I)) per row, summed over latent dimensions."""
    return 0.5 * (mean.square() + logvar.exp() - logvar - 1).sum(dim=-1)


def vib_terms(head, x, target, epsilon):
    """Per-row cross-entropy on a sampled latent and per-row KL. epsilon: [B, latent]."""
    mean, logvar = head.posterior(x)
    latent = mean + logvar.mul(0.5).exp() * epsilon
    ce = F.cross_entropy(head.classifier(latent), target, reduction="none")
    return ce, diagonal_kl(mean, logvar)


def truncate_after(encoder, tap):
    """Drop Conformer layers after `tap`. Layer `tap` and earlier outputs are unchanged."""
    conformer = encoder.model[1].transformer.encoder
    if not 1 <= tap <= len(conformer.layers):
        raise ValueError(f"Tap must be a Conformer layer in 1..{len(conformer.layers)}")
    conformer.layers = nn.ModuleList(list(conformer.layers)[:tap])
    return encoder


class TapMeanPool(nn.Module):
    """Masked time mean of one Conformer layer, with an autograd path for fine-tuning.

    Use torch.no_grad or inference_mode for frozen extraction. The hidden-state list from
    SpeechBrain is [input, layer 1, ..., layer N], so index `tap` is Conformer layer `tap`,
    the same index the pooled feature cache uses.
    """

    def __init__(self, encoder, tap):
        super().__init__()
        self.encoder, self.tap = truncate_after(encoder, tap), tap

    def forward(self, waves):
        if not waves:
            raise ValueError("At least one waveform is required")
        enc = self.encoder
        srcs = [enc._frontend(wave) for wave in waves]
        n_frames = torch.tensor([len(src) for src in srcs], device=enc.device)
        longest = int(n_frames.max())
        batch = torch.stack([F.pad(src, (0, 0, 0, longest - len(src))) for src in srcs])
        _, hidden = enc.model[1](batch, n_frames.float() / longest)
        if len(hidden) != self.tap + 1:
            raise RuntimeError(f"Expected {self.tap + 1} hidden states, got {len(hidden)}")
        pooled = ae.masked_mean_pool(hidden[self.tap].float(), ae.frame_mask(n_frames, longest))
        return pooled, n_frames


class FinetuneKLModel(nn.Module):
    """Pooled Layer 20 -> fixed standardization -> variational head.

    The standardization statistics come from the pretrained encoder on the training draw
    and stay fixed, so frozen and fine-tuned arms see the same input transform.
    """

    def __init__(self, pool, mean, std, head, finetune):
        super().__init__()
        self.pool, self.head, self.finetune = pool, head, bool(finetune)
        self.register_buffer("feature_mean", torch.as_tensor(mean, dtype=torch.float32).clone())
        self.register_buffer("feature_std", torch.as_tensor(std, dtype=torch.float32).clone())
        encoder = pool.encoder
        encoder.requires_grad_(False)
        if self.finetune:
            # As in PR #18 arm C: the CNN front end and Conformer train; fbank and normalizer stay fixed.
            encoder.model.requires_grad_(True)
        self.train(True)

    def train(self, mode=True):
        super().train(mode)
        encoder = self.pool.encoder
        encoder.normalize.eval()
        encoder.compute_fbank.eval()
        if not self.finetune:
            encoder.eval()
        return self

    def features(self, waves):
        if self.finetune:
            pooled, _ = self.pool(waves)
        else:
            with torch.no_grad():
                pooled, _ = self.pool(waves)
        return (pooled - self.feature_mean) / self.feature_std

    def forward(self, waves):
        return self.head(self.features(waves))

    def encoder_parameters(self):
        return [p for p in self.pool.encoder.model.parameters() if p.requires_grad]

    def parameter_groups(self, head_lr, head_decay, encoder_lr, encoder_decay):
        """Head: decay on every parameter (E11). Encoder: decay on matrices only (arm C)."""
        groups = [{"params": list(self.head.parameters()), "lr": head_lr,
                   "weight_decay": head_decay, "name": "head"}]
        if self.finetune:
            params = self.encoder_parameters()
            groups += [
                {"params": [p for p in params if p.ndim >= 2], "lr": encoder_lr,
                 "weight_decay": encoder_decay, "name": "encoder_weights"},
                {"params": [p for p in params if p.ndim < 2], "lr": encoder_lr,
                 "weight_decay": 0.0, "name": "encoder_bias_and_norm"},
            ]
        return groups

    def trainable_state(self):
        """Everything a checkpoint needs beyond the pinned pretrained encoder."""
        state = {"head": self.head.state_dict(), "feature_mean": self.feature_mean.cpu(),
                 "feature_std": self.feature_std.cpu()}
        if self.finetune:
            state["encoder"] = self.pool.encoder.model.state_dict()
        return state

    def load_trainable_state(self, state):
        self.head.load_state_dict(state["head"], strict=True)
        self.feature_mean.copy_(state["feature_mean"])
        self.feature_std.copy_(state["feature_std"])
        if self.finetune:
            self.pool.encoder.model.load_state_dict(state["encoder"], strict=True)
        elif "encoder" in state:
            raise ValueError("A frozen-arm model cannot load fine-tuned encoder weights")
