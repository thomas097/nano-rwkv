import torch
import torch.nn as nn
import torch.nn.functional as F


class RWKV7Block(nn.Module):
    """RWKV-7 ("Goose") residual block with packed recurrent state.

    Combines a pre-norm Token Shift + WKV time-mixing sub-block and a 
    pre-norm Token Shift + squared-ReLU channel-mixing sub-block. All 
    recurrent state (previous tokens and multi-head WKV matrices) is 
    packed into a single 2D tensor `s` of shape `(batch_size, state_size)`.

    Attributes:
        hidden_size (int): Total model embedding dimension `D`.
        num_heads (int): Number of attention/WKV heads `H` (must divide `hidden_size`).
        head_size (int): Per-head feature dimension `N = D // H`.
        ffn_size (int): Hidden projection dimension for the channel-mixing FFN.
        state_size (int): Total number of state elements per batch item.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        ffn_mult: float,
        lora_rank: int,
        eps: float = 1e-6,
    ) -> None:
        """Initializes the RWKV-7 block and precomputes packed state offsets.

        Args:
            hidden_size (int): Model embedding dimension `D`.
            num_heads (int): Number of heads `H`; `hidden_size` must be divisible by `num_heads`.
            ffn_mult (float): Multiplier applied to `hidden_size` to set channel-mixing hidden size.
            lora_rank (int): Rank used for low-rank projections in time mixing.
            eps (float, optional): Small constant added to norms and denominators for numerical stability.

        Raises:
            ValueError: If `hidden_size` is not divisible by `num_heads`.
        """
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})."
            )

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_size = hidden_size // num_heads
        self.ffn_size = int(hidden_size * ffn_mult)
        self.eps = eps

        d = hidden_size
        h = num_heads
        n = self.head_size

        # State layout per batch element:
        # [0 : d]                     -> prev_x_tm: (B, D)
        # [d : d + h * n * n]         -> wkv_state: (B, H, N, N)
        # [d + h * n * n : state_size]-> prev_x_cm: (B, D)
        self._tm_shift_end = d
        self._wkv_end = d + h * n * n
        self.state_size = self._wkv_end + d

        # Pre-norm layers
        self.ln_tm = nn.LayerNorm(d)
        self.ln_cm = nn.LayerNorm(d)
        self.ln_wkv = nn.GroupNorm(num_groups=h, num_channels=d, eps=1e-5)

        # Time-mixing token-shift interpolation weights: lerp(x_t, x_{t-1}, mu)
        self.mu_r = nn.Parameter(torch.ones(1, 1, d) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(1, 1, d) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(1, 1, d) * 0.5)
        self.mu_w = nn.Parameter(torch.ones(1, 1, d) * 0.5)
        self.mu_a = nn.Parameter(torch.ones(1, 1, d) * 0.5)
        self.mu_g = nn.Parameter(torch.ones(1, 1, d) * 0.5)

        # Key scaling & in-context replacement factors
        self.k_scale = nn.Parameter(torch.ones(1, 1, d))
        self.a_alpha = nn.Parameter(torch.zeros(1, 1, d))
        self.bonus = nn.Parameter(torch.zeros(1, h, n))

        # Main time-mixing linear projections
        self.proj_r = nn.Linear(d, d, bias=False)
        self.proj_k = nn.Linear(d, d, bias=False)
        self.proj_v = nn.Linear(d, d, bias=False)
        self.proj_out = nn.Linear(d, d, bias=False)

        # Low-rank projections for decay (w), learning rate (a), and gate (g)
        self.w_down = nn.Linear(d, lora_rank, bias=False)
        self.w_up = nn.Linear(lora_rank, d, bias=True)

        self.a_down = nn.Linear(d, lora_rank, bias=False)
        self.a_up = nn.Linear(lora_rank, d, bias=True)

        self.g_down = nn.Linear(d, lora_rank, bias=False)
        self.g_up = nn.Linear(lora_rank, d, bias=False)

        # Channel-mixing token-shift weight and FFN projections
        self.mu_cm = nn.Parameter(torch.ones(1, 1, d) * 0.5)
        self.cm_key = nn.Linear(d, self.ffn_size, bias=False)
        self.cm_val = nn.Linear(self.ffn_size, d, bias=False)

    def init_state(
        self,
        batch_size: int,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Creates a zero-initialized packed state tensor for a given batch size.

        Args:
            batch_size  (int): Number of sequences in the batch.
            device (torch.device, optional): Target device for the state tensor.
            dtype (torch.dtype, optional): Data type for the state tensor.

        Returns:
            Zero tensor of shape `(batch_size, state_size)`.
        """
        return torch.zeros((batch_size, self.state_size), device=device, dtype=dtype)

    @staticmethod
    def _lerp(curr: torch.Tensor, prev: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Linearly interpolates between current and previous tensors: `curr + (prev - curr) * weight`."""
        return curr + (prev - curr) * weight

    def _time_mix(
        self,
        x: torch.Tensor,
        prev_x: torch.Tensor,
        wkv_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs RWKV-7 token shift and dynamic delta-rule WKV recurrence over `x`.

        Args:
            x (torch.Tensor): Normalized sequence input of shape `(B, T, D)`.
            prev_x (torch.Tensor): Previous token before `x[:, 0]` of shape `(B, D)`.
            wkv_state (torch.Tensor): Recurrent WKV matrix state of shape `(B, H, N, N)`.

        Returns:
            Tuple of:
                - `tm_out`: Time-mixed sequence output of shape `(B, T, D)`.
                - `next_prev_x`: Last token of `x` of shape `(B, D)`.
                - `next_wkv_state`: Updated WKV state of shape `(B, H, N, N)`.
        """
        batch_size, seq_len, _ = x.shape
        h, n = self.num_heads, self.head_size

        # Build shifted sequence (B, T, D) without branching: [prev_x, x[:, :-1]]
        padded = torch.cat([prev_x.unsqueeze(1), x], dim=1)
        shifted = padded[:, :seq_len, :]
        next_prev_x = x[:, -1, :]

        xr = self._lerp(x, shifted, self.mu_r)
        xk = self._lerp(x, shifted, self.mu_k)
        xv = self._lerp(x, shifted, self.mu_v)
        xw = self._lerp(x, shifted, self.mu_w)
        xa = self._lerp(x, shifted, self.mu_a)
        xg = self._lerp(x, shifted, self.mu_g)

        r = self.proj_r(xr).view(batch_size, seq_len, h, n)
        k_raw = self.proj_k(xk)
        v = self.proj_v(xv).view(batch_size, seq_len, h, n)

        # Removal key kappa (normalized per head) and replacement key k_tilde
        kappa = (k_raw * self.k_scale).view(batch_size, seq_len, h, n)
        norm = torch.sqrt((kappa * kappa).sum(dim=-1, keepdim=True) + self.eps)
        kappa_hat = kappa / norm

        a_gate = torch.sigmoid(self.a_up(self.a_down(xa))).view(batch_size, seq_len, h, n)
        alpha = self.a_alpha.view(1, 1, h, n)
        k_tilde = k_raw.view(batch_size, seq_len, h, n) * (1.0 + (a_gate - 1.0) * alpha)

        # Per-channel decay w in (0, 1) and output gate g in (0, 1)
        decay_pre = torch.tanh(self.w_down(xw))
        w = torch.exp(-torch.exp(-0.5 * torch.sigmoid(self.w_up(decay_pre)))).view(
            batch_size, seq_len, h, n
        )
        gate = torch.sigmoid(self.g_up(F.silu(self.g_down(xg)))).view(
            batch_size, seq_len, h, n
        )

        # Recurrent WKV state evolution across sequence length T
        state = wkv_state
        outputs = []
        for t in range(seq_len):
            r_t = r[:, t]          # (B, H, N)
            k_t = k_tilde[:, t]    # (B, H, N)
            v_t = v[:, t]          # (B, H, N)
            w_t = w[:, t]          # (B, H, N)
            a_t = a_gate[:, t]     # (B, H, N)
            kh_t = kappa_hat[:, t] # (B, H, N)

            # Transition: S_t = S_{t-1} * diag(w_t) - (S_{t-1} @ kh_t) * (a_t * kh_t)^T + v_t^T * k_t
            kh_col = kh_t.unsqueeze(-1)              # (B, H, N, 1)
            ak_row = (a_t * kh_t).unsqueeze(-2)      # (B, H, 1, N)
            sk = torch.matmul(state, kh_col)         # (B, H, N, 1)
            delta = torch.matmul(sk, ak_row)         # (B, H, N, N)
            kv = torch.matmul(v_t.unsqueeze(-1), k_t.unsqueeze(-2))  # (B, H, N, N)

            state = state * w_t.unsqueeze(-2) - delta + kv

            # Readout + in-token bonus
            y_state = torch.matmul(r_t.unsqueeze(-2), state).squeeze(-2)  # (B, H, N)
            bonus_weight = (r_t * (self.bonus * k_t)).sum(dim=-1, keepdim=True)
            y_t = y_state + bonus_weight * v_t
            outputs.append(y_t)

        y_seq = torch.stack(outputs, dim=1) * gate  # (B, T, H, N)
        y_flat = y_seq.reshape(batch_size * seq_len, self.hidden_size)
        y_norm = self.ln_wkv(y_flat).view(batch_size, seq_len, self.hidden_size)
        tm_out = self.proj_out(y_norm)

        return tm_out, next_prev_x, state

    def _channel_mix(
        self,
        x: torch.Tensor,
        prev_x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Runs RWKV-7 token-shifted squared-ReLU channel mixing over `x`.

        Args:
            x (torch.Tensor): Normalized sequence input of shape `(B, T, D)`.
            prev_x (torch.Tensor): Previous token before `x[:, 0]` of shape `(B, D)`.

        Returns:
            Tuple of:
                - `cm_out`: Channel-mixed sequence output of shape `(B, T, D)`.
                - `next_prev_x`: Last token of `x` of shape `(B, D)`.
        """
        _, seq_len, _ = x.shape
        padded = torch.cat([prev_x.unsqueeze(1), x], dim=1)
        shifted = padded[:, :seq_len, :]
        next_prev_x = x[:, -1, :]

        x_mix = self._lerp(x, shifted, self.mu_cm)
        hidden = torch.square(F.relu(self.cm_key(x_mix)))
        cm_out = self.cm_val(hidden)
        return cm_out, next_prev_x

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Applies the RWKV-7 block to a sequence tensor and updates the packed state.

        Args:
            x (torch.Tensor): Input sequence tensor of shape `(batch_size, seq_len, hidden_size)`.
            s (torch.Tensor): Packed state tensor of shape `(batch_size, state_size)`.

        Returns:
            Tuple `(out, next_s)` where `out` has shape
            `(batch_size, seq_len, hidden_size)` and `next_s` has shape
            `(batch_size, state_size)`.
        """
        batch_size = x.shape[0]
        h, n = self.num_heads, self.head_size

        # Unpack state components with fixed indices
        tm_prev_x = s[:, : self._tm_shift_end]
        wkv_state = s[:, self._tm_shift_end : self._wkv_end].view(batch_size, h, n, n)
        cm_prev_x = s[:, self._wkv_end :]

        # Time-mixing residual branch
        tm_delta, next_tm_prev_x, next_wkv_state = self._time_mix(
            self.ln_tm(x), tm_prev_x, wkv_state
        )
        x = x + tm_delta

        # Channel-mixing residual branch
        cm_delta, next_cm_prev_x = self._channel_mix(self.ln_cm(x), cm_prev_x)
        out = x + cm_delta

        # Repack updated state
        next_s = torch.cat(
            [
                next_tm_prev_x,
                next_wkv_state.reshape(batch_size, h * n * n),
                next_cm_prev_x,
            ],
            dim=-1,
        )
        return out, next_s


if __name__ == "__main__":
    torch.manual_seed(0)
    block = RWKV7Block(hidden_size=128, num_heads=4, ffn_mult=4.0, lora_rank=16).eval()

    print("Number of parameters:", sum([p.numel() for p in block.parameters()]))

    x = torch.randn(2, 8, 128)
    s = block.init_state(batch_size=2, dtype=x.dtype)

    out, next_s = block(x, s)
    print("Output shape:", out.shape)
    print("Next state shape:", next_s.shape)