"""Token-labeling network: embeddings, local context, and raw label scores."""

import torch
from torch import nn

from encoder import FEATURE_NAMES, FEATURE_SIZES


class TokenEmbeddings(nn.Module):
    """Convert four fixed feature IDs into one learnable vector per token."""

    def __init__(self, embedding_dim: int = 24) -> None:
        super().__init__()

        if type(embedding_dim) is not int or embedding_dim <= 0:
            raise ValueError('embedding_dim must be a positive integer.')

        self.embedding_dim = embedding_dim

        # Each table holds a vector for every ID in one feature column.
        # PyTorch initializes real rows randomly; row 0 is zero padding.
        self.tables = nn.ModuleDict({
            name: nn.Embedding(size, embedding_dim, padding_idx=0)
            for name, size in zip(FEATURE_NAMES, FEATURE_SIZES)
        })

    def forward(self, feature_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """[batch, positions, 4] IDs -> [batch, positions, embedding_dim]."""
        if feature_ids.ndim != 3 or feature_ids.shape[-1] != len(FEATURE_NAMES):
            raise ValueError('feature_ids must have shape [batch, positions, 4].')

        if feature_ids.dtype != torch.long:
            raise ValueError('feature_ids must use torch.long integer IDs.')

        if mask.shape != feature_ids.shape[:2] or mask.dtype != torch.bool:
            raise ValueError('mask must be boolean with shape [batch, positions].')

        if mask.device != feature_ids.device:
            raise ValueError('mask and feature_ids must be on the same device.')

        # Ignore masked positions before lookup, even if they contain stray IDs.
        safe_ids = feature_ids.masked_fill(~mask.unsqueeze(-1), 0)

        vectors = [
            self.tables[name](safe_ids[..., column])
            for column, name in enumerate(FEATURE_NAMES)
        ]

        # For EACH token, combine its four feature vectors (spelling, length,
        # kind, case) into one embedding_dim-number vector. Tokens stay separate:
        # seven tokens still produce seven vectors, not one sentence vector.
        # stack adds a feature axis; sum(dim=0) sums only that axis.
        # Divide by sqrt(4) = 2 to keep the initial scale similar to one table.
        combined = torch.stack(vectors, dim=0).sum(dim=0) / len(FEATURE_NAMES) ** 0.5

        return combined.masked_fill(~mask.unsqueeze(-1), 0.0)

    @property
    def parameter_count(self) -> int:
        """Stored parameter entries, including the four reserved padding rows."""
        return sum(parameter.numel() for parameter in self.parameters())


class LocalContext(nn.Module):
    """Mix each token with nearby tokens, preserving one vector per position."""

    def __init__(self, embedding_dim: int = 24, context_dim: int = 24,
                 window_size: int = 5) -> None:
        super().__init__()

        for name, value in [('embedding_dim', embedding_dim), ('context_dim', context_dim),
                            ('window_size', window_size)]:
            if type(value) is not int or value <= 0:
                raise ValueError(f'{name} must be a positive integer.')

        if window_size % 2 == 0:
            raise ValueError('window_size must be odd so there is a center token.')

        self.embedding_dim = embedding_dim
        self.context_dim = context_dim
        self.window_size = window_size

        # With window_size=5, each output sees the center token plus two on
        # each side. The SAME learned filter is reused at every position.
        self.convolution = nn.Conv1d(
            in_channels=embedding_dim,
            out_channels=context_dim,
            kernel_size=window_size,
            padding=window_size // 2,
        )
        self.activation = nn.ReLU()

    def forward(self, vectors: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """[batch, positions, embedding_dim] -> [batch, positions, context_dim]."""
        if vectors.ndim != 3 or vectors.shape[-1] != self.embedding_dim:
            raise ValueError('vectors must have shape [batch, positions, embedding_dim].')

        if vectors.shape[1] == 0 or not vectors.is_floating_point():
            raise ValueError('vectors must be floating point with at least one position.')

        if mask.shape != vectors.shape[:2] or mask.dtype != torch.bool:
            raise ValueError('mask must be boolean with shape [batch, positions].')

        if mask.device != vectors.device:
            raise ValueError('mask and vectors must be on the same device.')

        # Clear padding BEFORE mixing neighbors so it cannot affect real tokens.
        safe_vectors = vectors.masked_fill(~mask.unsqueeze(-1), 0.0)

        # Conv1d expects [batch, channels, positions]. Swap axes for the call,
        # then swap back. This rearranges the tensor, not the sentence order.
        channels_first = safe_vectors.transpose(1, 2)
        mixed = self.convolution(channels_first).transpose(1, 2)

        # ReLU keeps positive values and replaces negative values with zero.
        # It lets the eventual network express more than a linear mapping.
        contextual = self.activation(mixed)

        # Bias and neighbors can create values at padded output positions.
        # Clear those again before passing to any later layer.
        return contextual.masked_fill(~mask.unsqueeze(-1), 0.0)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class TokenEncoder(nn.Module):
    """The feature-processing portion: embeddings followed by local context."""

    def __init__(self, embedding_dim: int = 24, context_dim: int = 24,
                 window_size: int = 5) -> None:
        super().__init__()

        self.embeddings = TokenEmbeddings(embedding_dim)
        self.context = LocalContext(embedding_dim, context_dim, window_size)

    def forward(self, feature_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        vectors = self.embeddings(feature_ids, mask)

        return self.context(vectors, mask)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class TokenTagger(nn.Module):
    """Complete network: one raw score per label, for each input token."""

    def __init__(self, num_labels: int, embedding_dim: int = 24,
                 context_dim: int = 24, window_size: int = 5) -> None:
        super().__init__()

        if type(num_labels) is not int or num_labels <= 0:
            raise ValueError('num_labels must be a positive integer.')

        self.num_labels = num_labels
        self.encoder = TokenEncoder(embedding_dim, context_dim, window_size)

        # One shared classifier acts on every token separately. Each label has
        # its own weights over the context coordinates, plus one bias.
        # The caller gets num_labels from labels.json, rather than guessing it.
        self.classifier = nn.Linear(context_dim, num_labels)

    def forward(self, feature_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """[batch, positions, 4] -> [batch, positions, num_labels] raw scores."""
        contextual = self.encoder(feature_ids, mask)
        logits = self.classifier(contextual)

        # Scores (logits) are not probabilities. Leave them raw for the
        # cross-entropy loss; argmax can pick a label at each REAL position.
        # Zero padded scores are placeholders, not predictions. The loss and
        # metrics must still ignore them using -100 targets / the mask.
        return logits.masked_fill(~mask.unsqueeze(-1), 0.0)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
