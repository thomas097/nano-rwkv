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

        self.blocks = nn.ModuleList()
        for _ in range(cfg.num_blocks):
            self.blocks.append(
                RWKV7Block(
                    hidden_size=cfg.hidden_size,
                    num_heads=cfg.num_heads,
                    ffn_mult=cfg.ffn_mult,
                    lora_rank=cfg.lora_rank,
                )
            )

    def init_states(
        self,
        batch_size: int,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> list[torch.Tensor]:
        """Creates a list of zero-initialized packed state tensors for a given batch size.

        Args:
            batch_size  (int): Number of sequences in the batch.
            device (torch.device, optional): Target device for the state tensor.
            dtype (torch.dtype, optional): Data type for the state tensor.

        Returns:
            List of zero tensors of shape `(batch_size, state_size)`.
        """
        states = []
        for block in self.blocks.children():
            states.append(
                torch.zeros(size=(batch_size, block.state_size), device=device, dtype=dtype) # type:ignore
            )
        return states

    def forward(self, input_ids: torch.Tensor, states: list[torch.Tensor]) -> torch.Tensor:
        """Computes vocabulary logits for a batch of input token IDs.

            Args:
                input_ids (torch.Tensor): Integer tensor of token indices with shape
                    `(batch_size, seq_len)`.
                states (list[Tensor]): List of initial states.

            Returns:
                Float tensor of unnormalized vocabulary logits with shape
                `(batch_size, seq_len, vocab_size)`.
            """
        x = self.embeddings(input_ids)

        for block, state in zip(self.blocks, states):
            x = block(x, s=state)

        logits = F.linear(x, self.embeddings.weight)
        return logits