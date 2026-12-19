"""PyTorch TextCNN architecture. Imported only when CNN inference/training is needed."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class TextCNNNetwork(nn.Module):
    """Embedding + parallel 1D convolutions + max pooling + 3-class classifier."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        num_filters: int = 96,
        kernel_sizes: tuple[int, ...] = (2, 3, 4, 5),
        num_classes: int = 3,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convolutions = nn.ModuleList(
            [nn.Conv1d(embedding_dim, num_filters, kernel_size=k) for k in kernel_sizes]
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # [batch, length, embedding] -> [batch, embedding, length]
        embedded = self.embedding(input_ids).transpose(1, 2)
        token_mask = input_ids.ne(0).to(dtype=embedded.dtype).unsqueeze(1)
        pooled = []
        for conv in self.convolutions:
            activated = torch.relu(conv(embedded))
            kernel_size = conv.kernel_size[0]
            # Ignore convolution windows containing padding. Without this mask,
            # learned convolution biases can win max-pooling on padded positions.
            valid_windows = F.avg_pool1d(
                token_mask, kernel_size=kernel_size, stride=1
            ).eq(1.0)
            masked = activated.masked_fill(~valid_windows, torch.finfo(activated.dtype).min)
            pooled_value = masked.amax(dim=2)
            # Empty/very short text pairs can have no full valid window for a
            # larger kernel. Fall back to unmasked pooling for that sample.
            has_valid = valid_windows.any(dim=2)
            pooled.append(torch.where(has_valid, pooled_value, activated.amax(dim=2)))
        features = torch.cat(pooled, dim=1)
        return self.classifier(self.dropout(features))
