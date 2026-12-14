#!/usr/bin/env python3
"""Fixed 201 nt RNA-FM, sequence and RiNALMo prediction model."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn

def find_rnafm_weight(rnafm_dir: Path) -> Optional[str]:
    if not rnafm_dir.exists():
        return None
    candidates = []
    for pattern in ["*.pt", "*.pth", "*.bin"]:
        candidates.extend(list(rnafm_dir.rglob(pattern)))
    if not candidates:
        return None
    candidates = sorted(candidates, key=lambda p: ("rna" not in p.name.lower(), len(str(p))))
    return str(candidates[0])


def load_rnafm(rnafm_dir: str, device: torch.device):
    rnafm_path = Path(rnafm_dir)
    if not rnafm_path.exists():
        raise FileNotFoundError(rnafm_path)

    sys.path.insert(0, str(rnafm_path))
    try:
        import fm  # type: ignore
    except Exception as e:
        raise ImportError(f"Cannot import fm from {rnafm_dir}. Original error: {repr(e)}")

    weight = find_rnafm_weight(rnafm_path)
    print("[RNA-FM] dir:", rnafm_path)
    print("[RNA-FM] candidate weight:", weight)

    errors = []
    model = None
    alphabet = None

    try:
        model, alphabet = fm.pretrained.rna_fm_t12()
    except Exception as e:
        errors.append(("rna_fm_t12()", repr(e)))

    if model is None and weight is not None:
        for call_name in ["model_location", "checkpoint_path", "path"]:
            try:
                model, alphabet = fm.pretrained.rna_fm_t12(**{call_name: weight})
                break
            except Exception as e:
                errors.append((f"rna_fm_t12({call_name}=weight)", repr(e)))

    if model is None:
        msg = "\n".join([f"{k}: {v}" for k, v in errors])
        raise RuntimeError(f"Failed to load RNA-FM. Tried APIs:\n{msg}")

    batch_converter = alphabet.get_batch_converter()
    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, alphabet, batch_converter


class CNNTokenEncoder(nn.Module):
    def __init__(self, input_dim=640, channels=256, kernel_size=5, layers=2, dropout=0.10):
        super().__init__()
        mods = []
        in_ch = input_dim
        pad = kernel_size // 2
        for _ in range(layers):
            mods.extend([
                nn.Conv1d(in_ch, channels, kernel_size=kernel_size, padding=pad),
                nn.BatchNorm1d(channels),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            in_ch = channels
        self.net = nn.Sequential(*mods)
        self.channels = channels

    def forward(self, x):
        z = x.transpose(1, 2)
        z = self.net(z)
        return z.transpose(1, 2)


class MultiScaleConvBiLSTMEncoder(nn.Module):
    """
    输入：
        x: [B, L, C]

    处理：
        多尺度 Conv1D(k=3,7,15, same padding)
        -> 通道拼接
        -> BiLSTM

    输出：
        tokens: [B, L, 2 * lstm_hidden]
    """

    def __init__(
        self,
        input_dim: int,
        conv_channels: int = 64,
        lstm_hidden: int = 64,
        lstm_layers: int = 1,
        dropout: float = 0.10,
        kernel_sizes=(3, 7, 15),
    ):
        super().__init__()

        self.input_dim = int(input_dim)
        self.kernel_sizes = tuple(int(k) for k in kernel_sizes)

        if self.input_dim <= 0:
            raise ValueError(f"input_dim must be > 0, got {self.input_dim}")

        if len(self.kernel_sizes) == 0:
            raise ValueError("kernel_sizes must not be empty")

        for k in self.kernel_sizes:
            if k <= 0 or k % 2 == 0:
                raise ValueError(
                    f"all kernel sizes must be positive odd integers, got {self.kernel_sizes}"
                )

        self.conv_branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(
                    in_channels=self.input_dim,
                    out_channels=int(conv_channels),
                    kernel_size=k,
                    padding=k // 2,
                ),
                nn.BatchNorm1d(int(conv_channels)),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            for k in self.kernel_sizes
        ])

        conv_out_dim = int(conv_channels) * len(self.kernel_sizes)

        self.lstm = nn.LSTM(
            input_size=conv_out_dim,
            hidden_size=int(lstm_hidden),
            num_layers=int(lstm_layers),
            batch_first=True,
            bidirectional=True,
            dropout=dropout if int(lstm_layers) > 1 else 0.0,
        )

        self.out_dim = int(lstm_hidden) * 2
        self.out_norm = nn.LayerNorm(self.out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C]
        if x.ndim != 3:
            raise ValueError(
                f"expected x with shape [B, L, C], got {tuple(x.shape)}"
            )

        if x.shape[-1] != self.input_dim:
            raise ValueError(
                f"expected input feature dim={self.input_dim}, "
                f"got {x.shape[-1]}"
            )

        x = x.transpose(1, 2)  # [B, C, L]

        multi_scale = [
            branch(x)
            for branch in self.conv_branches
        ]

        x = torch.cat(multi_scale, dim=1)  # [B, C_total, L]
        x = x.transpose(1, 2)              # [B, L, C_total]

        x, _ = self.lstm(x)

        return self.out_norm(x)


class ChannelAdaptiveFusionHead(nn.Module):
    """Fuse the fixed Center/Mean/Max/Attention readouts channel by channel."""

    branch_dim = 384
    branch_count = 4
    dim = 192

    def __init__(self):
        super().__init__()
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.branch_dim, self.dim),
                nn.LayerNorm(self.dim),
                nn.GELU(),
            )
            for _ in range(self.branch_count)
        ])
        self.gate = nn.Sequential(
            nn.Linear(self.branch_dim * self.branch_count, self.dim),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(self.dim, self.dim * self.branch_count),
        )
        self.out = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.dim),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(self.dim, 1),
        )

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        expected_width = self.branch_dim * self.branch_count
        if pooled.ndim != 2 or pooled.shape[1] != expected_width:
            raise ValueError(
                "ChannelAdaptiveFusionHead requires [B,1536] pooled input, "
                f"got {tuple(pooled.shape)}"
            )
        branches = pooled.split(self.branch_dim, dim=-1)
        if len(branches) != self.branch_count:
            raise RuntimeError("pooled readout split did not produce four branches")
        tokens = torch.stack(
            [projection(value) for projection, value in zip(self.projections, branches)],
            dim=1,
        )
        gates = torch.sigmoid(self.gate(pooled)).view(
            -1,
            self.branch_count,
            self.dim,
        )
        weights = gates / gates.sum(dim=1, keepdim=True).clamp_min(1e-8)
        hidden = (tokens * weights).sum(dim=1)
        logits = self.out(hidden).reshape(-1)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("prediction head produced non-finite logits")
        return logits


class ComplementaryLocalResidualFusion(nn.Module):
    """Keep RNA-FM as the main path and add the frozen gated local residual."""

    def __init__(self, token_dim: int, dropout: float):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(token_dim * 2, token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, token_dim),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, -2.0)
        self.local_scale = nn.Parameter(torch.tensor(1.0))
        self.out_norm = nn.LayerNorm(token_dim)

    def forward(
        self,
        rna_tokens: torch.Tensor,
        local_tokens: torch.Tensor,
    ) -> torch.Tensor:
        gate = torch.sigmoid(
            self.gate(torch.cat([rna_tokens, local_tokens], dim=-1))
        )
        return self.out_norm(
            rna_tokens + self.local_scale * gate * local_tokens
        )


class PairGeometryEncoder(nn.Module):
    """Encode RiNALMo pair probabilities while preserving both residue axes."""

    def __init__(self, pair_channels: int, dropout: float):
        super().__init__()
        channels = int(pair_channels)
        self.stem = nn.Sequential(
            nn.Conv2d(
                1,
                channels,
                kernel_size=5,
                padding=2,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )
        self.residual = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(
                channels,
                channels,
                kernel_size=1,
                bias=False,
            ),
            nn.Dropout2d(dropout),
        )
        self.out_norm = nn.BatchNorm2d(channels)
        self.out_channels = channels

    def forward(self, pair_prob: torch.Tensor) -> torch.Tensor:
        if (
            pair_prob.ndim != 3
            or pair_prob.shape[-1] != pair_prob.shape[-2]
        ):
            raise ValueError(
                "pair_prob must have shape [B,L,L], "
                f"got {tuple(pair_prob.shape)}"
            )
        pair = self.stem(pair_prob.unsqueeze(1))
        pair = self.out_norm(pair + self.residual(pair))
        return pair.permute(0, 2, 3, 1).contiguous()


class PairConditionedSequenceMessage(nn.Module):
    """Route sequence_j to sequence_i through the 16 frozen top-k pair edges."""

    def __init__(
        self,
        sequence_dim: int,
        pair_dim: int,
        dropout: float,
        top_k: int = 0,
    ):
        super().__init__()
        self.top_k = int(top_k)
        self.edge_score = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, pair_dim),
            nn.GELU(),
            nn.Linear(pair_dim, 1),
        )
        self.value = nn.Sequential(
            nn.LayerNorm(sequence_dim),
            nn.Linear(sequence_dim, sequence_dim),
        )
        self.context = nn.Sequential(
            nn.Linear(sequence_dim, sequence_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate = nn.Sequential(
            nn.Linear(sequence_dim * 2, sequence_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(sequence_dim, sequence_dim),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, -2.0)
        self.residual_scale = nn.Parameter(torch.tensor(0.1))
        self.out_norm = nn.LayerNorm(sequence_dim)

    def forward(
        self,
        sequence: torch.Tensor,
        pair: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        edge_logits = self.edge_score(pair).squeeze(-1)
        if 0 < self.top_k < edge_logits.shape[-1]:
            top_values, top_indices = torch.topk(
                edge_logits,
                k=self.top_k,
                dim=-1,
            )
            masked = torch.full_like(edge_logits, -torch.inf)
            edge_logits = masked.scatter(
                -1,
                top_indices,
                top_values,
            )
        weights = torch.softmax(edge_logits, dim=-1)
        values = self.value(sequence)
        context = self.context(torch.bmm(weights, values))
        gate = torch.sigmoid(
            self.gate(torch.cat([sequence, context], dim=-1))
        )
        updated = self.out_norm(
            sequence + self.residual_scale * gate * context
        )
        return updated, weights


class PostInteractionConvBiLSTM(nn.Module):
    """Frozen residual depthwise Conv1D followed by a bidirectional LSTM."""

    def __init__(self, token_dim: int, dropout: float):
        super().__init__()
        self.local_refinement = nn.Sequential(
            nn.Conv1d(
                token_dim,
                token_dim,
                kernel_size=5,
                padding=2,
                groups=token_dim,
                bias=False,
            ),
            nn.Conv1d(token_dim, token_dim, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.local_norm = nn.LayerNorm(token_dim)
        self.long_range = nn.LSTM(
            input_size=token_dim,
            hidden_size=token_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.out_norm = nn.LayerNorm(token_dim)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        refined = self.local_refinement(
            sequence.transpose(1, 2)
        ).transpose(1, 2)
        refined = self.local_norm(sequence + refined)
        long_range, _ = self.long_range(refined)
        return self.out_norm(refined + long_range)


ARCHITECTURE_ID = "R005"


R005_TOKEN_DIM = 384


R005_PAIR_DIM = 8


R005_DROPOUT = 0.10


class RNAFMFeatureProvider:
    """One call per batch to the single shared, fully frozen RNA-FM model."""

    def __init__(self, model, batch_converter, device: torch.device):
        self.model = model
        self.batch_converter = batch_converter
        self.device = device
        self.forward_count = 0

    def representations(
        self,
        sequences: list[str],
        layers: list[int],
    ) -> dict[int, torch.Tensor]:
        requested = sorted(set(int(layer) for layer in layers))
        data = [(f"seq{i}", sequence) for i, sequence in enumerate(sequences)]
        _, _, tokens = self.batch_converter(data)
        tokens = tokens.to(self.device)
        with torch.no_grad():
            output = self.model(tokens, repr_layers=requested)
            max_len = max(len(sequence) for sequence in sequences)
            result = {
                layer: output["representations"][layer][
                    :, 1 : 1 + max_len
                ].contiguous()
                for layer in requested
            }
        self.forward_count += 1
        return result


class R005RNARepresentation(nn.Module):
    """Layer12 deep query attending to fixed layer3/6/9 memories."""

    def __init__(self):
        super().__init__()
        self.q = nn.Linear(640, 192)
        self.kv = nn.Linear(640, 192)
        self.attn = nn.MultiheadAttention(
            192,
            4,
            dropout=R005_DROPOUT,
            batch_first=True,
        )
        self.out = nn.Sequential(
            nn.Linear(192, 640),
            nn.Dropout(R005_DROPOUT),
            nn.LayerNorm(640),
        )

    def forward(
        self,
        representations: dict[int, torch.Tensor],
    ) -> torch.Tensor:
        memory = torch.cat(
            (
                representations[3],
                representations[6],
                representations[9],
            ),
            dim=1,
        )
        update, _ = self.attn(
            self.q(representations[12]),
            self.kv(memory),
            self.kv(memory),
            need_weights=False,
        )
        return representations[12] + self.out(update)


class R005Pooling(nn.Module):
    def __init__(self):
        super().__init__()
        self.generic_score = nn.Linear(R005_TOKEN_DIM, 1)
        self.out_dim = R005_TOKEN_DIM * 4


    def branches(self, z: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return center, mean, maximum and attention features."""
        center = z[:, z.shape[1] // 2]
        mean = z.mean(1)
        maximum = z.max(1).values
        weights = self.generic_score(z).squeeze(-1).softmax(-1)
        attended = torch.bmm(weights.unsqueeze(1), z).squeeze(1)
        return center, mean, maximum, attended


class _R005Backbone(nn.Module):
    """Fixed architecture with a frozen multi-layer RNA-FM."""

    FROZEN_ARCHITECTURE_ID = ARCHITECTURE_ID
    feature_dim = R005_TOKEN_DIM * 4

    def __init__(
        self,
        rnafm_model,
        batch_converter,
        device: torch.device,
        cgr_dim: int,
    ):
        super().__init__()
        if int(cgr_dim) != 5:
            raise ValueError(f"Fixed local feature dimension is 5, got {cgr_dim}")

        for parameter in rnafm_model.parameters():
            parameter.requires_grad_(False)
        rnafm_model.eval()

        self.variant = ARCHITECTURE_ID
        self.rnafm_model = rnafm_model
        self.device_ref = device
        self.feature_provider = RNAFMFeatureProvider(
            rnafm_model,
            batch_converter,
            device,
        )
        self.rnafm_layers = [3, 6, 9, 12]
        self.rna_representation = R005RNARepresentation()

        self.rna_branch = CNNTokenEncoder(640, 256, 5, 2, R005_DROPOUT)
        self.rna_token_proj = nn.Sequential(
            nn.Linear(256, R005_TOKEN_DIM),
            nn.GELU(),
            nn.Dropout(R005_DROPOUT),
            nn.LayerNorm(R005_TOKEN_DIM),
        )
        self.local_branch = MultiScaleConvBiLSTMEncoder(
            5,
            64,
            64,
            1,
            R005_DROPOUT,
            (3, 7, 15),
        )
        self.local_token_proj = nn.Sequential(
            nn.Linear(self.local_branch.out_dim, R005_TOKEN_DIM),
            nn.GELU(),
            nn.Dropout(R005_DROPOUT),
            nn.LayerNorm(R005_TOKEN_DIM),
        )
        self.base_fusion = ComplementaryLocalResidualFusion(
            R005_TOKEN_DIM,
            R005_DROPOUT,
        )
        self.pair_encoder = PairGeometryEncoder(
            R005_PAIR_DIM,
            R005_DROPOUT,
        )
        self.base_interaction = PairConditionedSequenceMessage(
            R005_TOKEN_DIM,
            R005_PAIR_DIM,
            R005_DROPOUT,
            16,
        )
        self.post_sequence = PostInteractionConvBiLSTM(
            R005_TOKEN_DIM,
            R005_DROPOUT,
        )
        self.pool = R005Pooling()
        self.classifier = ChannelAdaptiveFusionHead()

    def train(self, mode: bool = True):
        super().train(mode)
        self.rnafm_model.eval()
        return self


@dataclass
class R005Features:
    z: torch.Tensor
    center: torch.Tensor
    mean: torch.Tensor
    maximum: torch.Tensor
    attention: torch.Tensor
    pooled: torch.Tensor
    generic_attention_weights: torch.Tensor


class R005FeatureAdapter(nn.Module):
    """Non-invasive adapter exposing the exact R005 post-interaction features."""

    def __init__(self, r005: nn.Module):
        super().__init__()
        self.r005 = r005

    @property
    def rnafm_model(self):
        return self.r005.rnafm_model

    @property
    def classifier(self):
        return self.r005.classifier

    def train(self, mode: bool = True):
        super().train(mode)
        self.rnafm_model.eval()
        return self

    def extract(self, sequences, cgr, structure: torch.Tensor) -> R005Features:
        if structure is None:
            raise ValueError("R005 requires the in-memory RiNALMo pair matrix")
        b = self.r005
        representations = b.feature_provider.representations(sequences, b.rnafm_layers)
        raw_rna = b.rna_representation(representations)
        rna = b.rna_token_proj(b.rna_branch(raw_rna))
        local = b.local_token_proj(b.local_branch(cgr.to(rna.device, torch.float32)[..., :5]))
        pair = b.pair_encoder(structure.to(rna.device, torch.float32))
        sequence = b.base_fusion(rna, local)
        sequence, _ = b.base_interaction(sequence, pair)
        z = b.post_sequence(sequence)
        center, mean, maximum, attention = b.pool.branches(z)
        scores = b.pool.generic_score(z).squeeze(-1)
        weights = scores.softmax(-1)
        pooled = torch.cat((center, mean, maximum, attention), dim=-1)
        return R005Features(z, center, mean, maximum, attention, pooled, weights)


class CleanR005(nn.Module):
    """Fixed prediction model; keep parameter paths compatible with saved weights."""
    feature_dim = R005_TOKEN_DIM * 4

    def __init__(self, adapter: R005FeatureAdapter):
        super().__init__()
        self.adapter = adapter

    @property
    def rnafm_model(self):
        return self.adapter.rnafm_model

    @property
    def classifier(self):
        return self.adapter.classifier

    def train(self, mode: bool = True):
        super().train(mode)
        self.rnafm_model.eval()
        return self

    def forward(self, sequences, cgr, structure, return_features=False):
        features = self.adapter.extract(sequences, cgr, structure)
        logits = self.adapter.classifier(features.pooled)
        return (logits, features.pooled) if return_features else logits


def Model(rnafm_model, batch_converter, device: torch.device, cgr_dim: int) -> CleanR005:
    base = _R005Backbone(rnafm_model, batch_converter, device, cgr_dim)
    return CleanR005(R005FeatureAdapter(base))
