# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# Adapted from the code released with d'Ascoli et al., "Decoding individual
# words from non-invasive brain recordings" (neuraltrain/models/simpleconv.py,
# common.py and transformer.py), which is licensed CC BY-NC 4.0. The layers are
# unchanged; the pydantic configuration classes are replaced by a dataclass and
# the lazily-sized attention layer is given its input size explicitly.

"""Supervised word decoder of d'Ascoli et al.: SimpleConv with a per-subject
channel merger, attention pooling over time, and a sentence-level transformer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Any, List, Optional, Sequence

import torch
from torch import nn


# Position given to channels that do not exist (padding); the merger ignores them.
INVALID_POSITION = -0.1


@dataclass
class DascoliConfig:
    """Values of sentence_decoding/grids/defaults.py in the released code."""

    hidden: int = 160
    depth: int = 5
    kernel_size: int = 3
    dilation_growth: int = 2
    dilation_period: int = 5
    skip: bool = True
    batch_norm: bool = True
    dropout_input: float = 0.1
    glu: int = 2
    glu_context: int = 1
    initial_linear: int = 512
    merger_channels: int = 270
    merger_pos_dim: int = 2048
    merger_dropout: float = 0.2
    attention_hidden: int = 256
    use_transformer: bool = True
    transformer_depth: int = 16
    transformer_heads: int = 16
    transformer_attn_dropout: float = 0.1


class BahdanauAttention(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.Wa = nn.Linear(input_size, hidden_size)
        self.Va = nn.Linear(hidden_size, 1)

    def forward(self, keys: torch.Tensor) -> torch.Tensor:
        keys = keys.transpose(2, 1)  # (B, F, T) -> (B, T, F)
        scores = self.Va(torch.tanh(self.Wa(keys)))
        scores = scores.squeeze(2).unsqueeze(1)
        weights = nn.functional.softmax(scores, dim=-1)
        context = torch.bmm(weights, keys)
        return context.transpose(2, 1)  # (B, 1, F) -> (B, F, 1)


class SubjectLayers(nn.Module):
    """Per subject linear projection."""

    def __init__(self, in_channels: int, out_channels: int, n_subjects: int):
        super().__init__()
        self.weights = nn.Parameter(torch.empty(n_subjects, in_channels, out_channels))
        self.weights.data.normal_()
        self.weights.data *= 1 / in_channels**0.5

    def forward(self, x: torch.Tensor, subjects: torch.Tensor) -> torch.Tensor:
        N, C, D = self.weights.shape
        assert subjects.max() < N, "Subject index higher than number of subjects."
        weights = self.weights.gather(0, subjects.view(-1, 1, 1).expand(-1, C, D))
        return torch.einsum("bct,bcd->bdt", x, weights)


class FourierEmb(nn.Module):
    """Fourier positional embedding of 2-D positions in [0, 1]."""

    def __init__(self, dimension: int = 256, margin: float = 0.2):
        super().__init__()
        n_freqs = (dimension // 2) ** 0.5
        assert int(n_freqs**2 * 2) == dimension
        self.dimension = dimension
        self.margin = margin

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        *O, D = positions.shape
        assert D == 2
        n_freqs = (self.dimension // 2) ** 0.5
        freqs_y = torch.arange(n_freqs).to(positions)
        freqs_x = freqs_y[:, None]
        width = 1 + 2 * self.margin
        positions = positions + self.margin
        p_x = 2 * math.pi * freqs_x / width
        p_y = 2 * math.pi * freqs_y / width
        positions = positions[..., None, None, :]
        loc = (positions[..., 0] * p_x + positions[..., 1] * p_y).view(*O, -1)
        return torch.cat([torch.cos(loc), torch.sin(loc)], dim=-1)


class ChannelMerger(nn.Module):
    """Spatial attention from sensor positions to a fixed number of channels."""

    def __init__(self, chout: int, pos_dim: int, dropout: float, n_subjects: int):
        super().__init__()
        assert pos_dim % 4 == 0
        self.heads = nn.Parameter(torch.randn(n_subjects, chout, pos_dim, requires_grad=True))
        self.heads.data /= pos_dim**0.5
        self.dropout = dropout
        self.embedding = FourierEmb(pos_dim)

    def forward(
        self, meg: torch.Tensor, subject_ids: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        B, C, _T = meg.shape
        embedding = self.embedding(positions)
        score_offset = torch.zeros(B, C, device=meg.device)
        invalid_mask = (positions == INVALID_POSITION).all(dim=-1)
        score_offset[invalid_mask] = float("-inf")

        if self.training and self.dropout:
            center_to_ban = torch.rand(2, device=meg.device)
            banned = (positions - center_to_ban).norm(dim=-1) <= self.dropout
            score_offset[banned] = float("-inf")

        _, cout, pos_dim = self.heads.shape
        heads = self.heads.gather(0, subject_ids.view(-1, 1, 1).expand(-1, cout, pos_dim))
        scores = torch.einsum("bcd,bod->boc", embedding, heads)
        scores += score_offset[:, None]
        weights = torch.softmax(scores, dim=2)
        return torch.einsum("bct,boc->bot", meg, weights)


class ConvSequence(nn.Module):
    def __init__(
        self,
        channels: Sequence[int],
        kernel: int,
        dilation_growth: int,
        dilation_period: Optional[int],
        batch_norm: bool,
        dropout_input: float,
        skip: bool,
        glu: int,
        glu_context: int,
        activation: Any,
    ) -> None:
        super().__init__()
        dilation = 1
        channels = tuple(channels)
        self.skip = skip
        self.sequence = nn.ModuleList()
        self.glus = nn.ModuleList()
        for k, (chin, chout) in enumerate(zip(channels[:-1], channels[1:])):
            layers: List[nn.Module] = []
            is_last = k == len(channels) - 2

            if k == 0 and dropout_input:
                assert 0 < dropout_input < 1
                layers.append(nn.Dropout(dropout_input))

            if dilation_growth > 1:
                assert kernel % 2 != 0, "Supports only odd kernel with dilation for now"
            if dilation_period and (k % dilation_period) == 0:
                dilation = 1
            pad = kernel // 2 * dilation
            layers.append(nn.Conv1d(chin, chout, kernel, 1, pad, dilation=dilation))
            dilation *= dilation_growth
            # No normalisation or non-linearity after the last convolution.
            if not is_last:
                if batch_norm:
                    layers.append(nn.BatchNorm1d(num_features=chout))
                layers.append(activation())

            self.sequence.append(nn.Sequential(*layers))
            if glu and (k + 1) % glu == 0:
                self.glus.append(
                    nn.Sequential(
                        nn.Conv1d(chout, 2 * chout, 1 + 2 * glu_context, padding=glu_context),
                        nn.GLU(dim=1),
                    )
                )
            else:
                self.glus.append(None)  # type: ignore

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for module_idx, module in enumerate(self.sequence):
            old_x = x
            x = module(x)
            if self.skip and x.shape == old_x.shape:
                x = x + old_x
            glu = self.glus[module_idx]
            if glu is not None:
                x = glu(x)
        return x


class SimpleConvTimeAgg(nn.Module):
    """One word window (channels x time) -> one embedding."""

    def __init__(self, out_channels: int, n_subjects: int, config: DascoliConfig):
        super().__init__()
        self.merger = ChannelMerger(
            config.merger_channels,
            pos_dim=config.merger_pos_dim,
            dropout=config.merger_dropout,
            n_subjects=n_subjects,
        )
        self.initial_linear = nn.Sequential(
            nn.Conv1d(config.merger_channels, config.initial_linear, 1)
        )
        self.subject_layers = SubjectLayers(
            config.initial_linear, config.initial_linear, n_subjects
        )
        sizes = [config.initial_linear] + [config.hidden] * config.depth
        sizes[-1] = out_channels
        self.encoder = ConvSequence(
            sizes,
            kernel=config.kernel_size,
            dilation_growth=config.dilation_growth,
            dilation_period=config.dilation_period,
            batch_norm=config.batch_norm,
            dropout_input=config.dropout_input,
            skip=config.skip,
            glu=config.glu,
            glu_context=config.glu_context,
            activation=partial(nn.GELU),
        )
        self.time_agg_out = BahdanauAttention(out_channels, config.attention_hidden)

    def forward(
        self, x: torch.Tensor, subject_ids: torch.Tensor, channel_positions: torch.Tensor
    ) -> torch.Tensor:
        length = x.shape[-1]
        x = self.merger(x, subject_ids, channel_positions)
        x = self.initial_linear(x)
        x = self.subject_layers(x, subject_ids)
        x = self.encoder(x)
        assert x.shape[-1] >= length
        x = x[:, :, :length]
        return self.time_agg_out(x).squeeze(2)


class TransformerEncoder(nn.Module):
    """Transformer over the word embeddings of one sequence (x-transformers)."""

    def __init__(self, dim: int, depth: int, heads: int, attn_dropout: float):
        super().__init__()
        try:
            from x_transformers import Encoder
        except ImportError as exc:
            raise ImportError(
                "The d'Ascoli baseline needs the x-transformers package for its "
                "transformer. Install it in the container (see "
                "scripts/run_ds004408_dascoli_baseline.sh)."
            ) from exc
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by the number of heads ({heads})")
        self.transformer_encoder = Encoder(
            dim=dim,
            depth=depth,
            heads=heads,
            attn_dropout=attn_dropout,
            ff_dropout=0.0,
            use_scalenorm=True,
            use_rmsnorm=False,
            rotary_pos_emb=True,
            residual_attn=False,
            scale_residual=True,
            resi_dual=True,
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.transformer_encoder.forward(x, mask=mask)


class DascoliWordDecoder(nn.Module):
    """SimpleConv per word, then a transformer over the words of each sequence.

    Mirrors ``BrainModule`` of the released code: both stages are L2-normalised
    and, when the transformer is used, the loss is taken on its output only.
    """

    def __init__(self, out_channels: int, n_subjects: int, config: DascoliConfig):
        super().__init__()
        self.config = config
        self.model = SimpleConvTimeAgg(out_channels, n_subjects, config)
        self.transformer = (
            TransformerEncoder(
                out_channels,
                depth=config.transformer_depth,
                heads=config.transformer_heads,
                attn_dropout=config.transformer_attn_dropout,
            )
            if config.use_transformer
            else None
        )

    def forward(
        self,
        windows: torch.Tensor,
        subject_ids: torch.Tensor,
        channel_positions: torch.Tensor,
        sequence_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            windows: [N, C, T] word-locked windows.
            subject_ids: [N] subject index of each window.
            channel_positions: [N, C, 2] positions in [0, 1], INVALID_POSITION for padding.
            sequence_ids: [N] index of the sequence each window belongs to, in order.
        """
        y_pred = self.model(windows, subject_ids, channel_positions)
        y_pred = y_pred / y_pred.norm(dim=1, keepdim=True)
        if self.transformer is None:
            return y_pred

        groups = [
            (sequence_ids == uid).nonzero(as_tuple=True)[0]
            for uid in torch.unique_consecutive(sequence_ids)
        ]
        max_len = max(len(indices) for indices in groups)
        padded = y_pred.new_zeros(len(groups), max_len, y_pred.shape[1])
        mask = torch.zeros(len(groups), max_len, dtype=torch.bool, device=y_pred.device)
        for row, indices in enumerate(groups):
            padded[row, : len(indices)] = y_pred[indices]
            mask[row, : len(indices)] = True

        output = self.transformer(padded, mask=mask)
        out = torch.empty_like(y_pred)
        for row, indices in enumerate(groups):
            out[indices] = output[row, : len(indices)].to(out.dtype)
        return out / out.norm(dim=1, keepdim=True)
