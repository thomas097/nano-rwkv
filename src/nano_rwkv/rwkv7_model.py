import torch
import torch.nn as nn
import torch.nn.functional as F

from pydantic import BaseModel

from .rwkv7_block import RWKV7Block


class RWKV7Config(BaseModel):
    """Configuration object of an RWKV7Model.
    """
    vocab_size: int
    hidden_size: int
    num_blocks: int
    num_heads: int
    ffn_mult: float
    lora_rank: int
    padding_idx: int = 0


class RWKVModel(nn.Module):
  """RWKV-7 sequence model with weight-tied input and output projections.

    Maps token IDs through a shared embedding matrix, passes the sequence
    through a stack of RWKV-7 blocks, and projects the resulting hidden states
    back to vocabulary logits using the embedding weights.

    Attributes:
        embeddings: Token embedding table of shape `(vocab_size, hidden_size)`.
        blocks: Sequential container of `RWKV7Block` layers.
    """

  def __init__(self, cfg: RWKV7Config) -> None:
    """Initializes the RWKV-7 model from a configuration object.

        Args:
            cfg: Configuration object defining `vocab_size`, `hidden_size`,
              `padding_idx`, `num_heads`, `ffn_mult`, `lora_rank`, and
              `num_blocks`.
        """
    super().__init__()

    self.embeddings = nn.Embedding(
        num_embeddings=cfg.vocab_size,
        embedding_dim=cfg.hidden_size,
        padding_idx=cfg.padding_idx,
    )

    self.blocks = nn.Sequential(*[
        RWKV7Block(
            hidden_size=cfg.hidden_size,
            num_heads=cfg.num_heads,
            ffn_mult=cfg.ffn_mult,
            lora_rank=cfg.lora_rank,
        )
        for _ in range(cfg.num_blocks)
    ])

  def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
    """Computes vocabulary logits for a batch of input token IDs.

        Args:
            input_ids: Integer tensor of token indices with shape
              `(batch_size, seq_len)`.

        Returns:
            Float tensor of unnormalized vocabulary logits with shape
            `(batch_size, seq_len, vocab_size)`.
        """
    x = self.embeddings(input_ids)
    x = self.blocks(x)
    logits = F.linear(x, self.embeddings.weight)
    return logits