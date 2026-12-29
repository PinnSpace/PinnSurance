"""Residual SiLU networks used as value-function approximators.

Both classes implement the same plain pre-activation residual architecture::

    z_0     = silu(W_in * scale(x) + b_in)
    z_{l+1} = z_l + silu(W_l z_l + b_l)            l = 0, ..., num_layers - 1
    y       = W_out z_L + b_out

which needs a single matrix product per block. That matters for PINNs on Windows
(WDDM), where the cost of a training step with second-order derivatives is dominated
by the number of GPU kernel launches and not by the arithmetic.

``ModifiedMLP`` keeps its historical name for import compatibility; it is *not* the
gated encoder network of Wang, Teng and Perdikaris (2021).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn.functional import silu

FiLMParams = Sequence[tuple[Tensor, Tensor]]

_EMBED_GAIN = 3.0


class InputScaler(nn.Module):
    """Differentiable affine map ``[low, high] -> [-1, 1]``, feature by feature.

    The bounds are buffers, so they follow ``.to(...)`` and are stored in checkpoints.
    Autograd derivatives with respect to the unscaled input stay in physical units.
    """

    low: Tensor
    high: Tensor

    def __init__(self, low: Sequence[float] | Tensor, high: Sequence[float] | Tensor) -> None:
        super().__init__()
        lo = torch.as_tensor(low, dtype=torch.get_default_dtype()).detach().flatten().clone()
        hi = torch.as_tensor(high, dtype=torch.get_default_dtype()).detach().flatten().clone()
        if lo.shape != hi.shape:
            raise ValueError(f"low has {lo.numel()} entries but high has {hi.numel()}")
        if not torch.all(lo < hi):
            raise ValueError("every entry of low must be strictly below high")
        self.register_buffer("low", lo)
        self.register_buffer("high", hi)

    def forward(self, x: Tensor) -> Tensor:
        return (2.0 * x - (self.high + self.low)) / (self.high - self.low)


class FiLMModifiedMLP(nn.Module):
    """Residual SiLU MLP with optional feature-wise linear modulation (FiLM).

    With ``film_params = [(gamma_0, beta_0), ..., (gamma_{L-1}, beta_{L-1})]`` residual
    block ``l`` computes ``z + silu((1 + gamma_l) * (W_l z + b_l) + beta_l)``. Every
    ``gamma`` / ``beta`` must broadcast to ``(B, hidden_dim)``. ``film_params=None``
    gives the unconditioned network, identical to all-zero modulation.

    Args:
        in_dim: number of input features.
        hidden_dim: width of every hidden layer.
        num_layers: number of residual blocks (the input embedding is extra).
        out_dim: number of outputs.
        low, high: optional input box, mapped to ``[-1, 1]`` by :class:`InputScaler`.
        head_gain: Xavier gain of the output layer; ``0`` makes the initial output zero.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 160,
        num_layers: int = 4,
        out_dim: int = 1,
        low: Sequence[float] | Tensor | None = None,
        high: Sequence[float] | Tensor | None = None,
        head_gain: float = 0.1,
    ) -> None:
        super().__init__()
        if min(in_dim, hidden_dim, num_layers, out_dim) < 1:
            raise ValueError("in_dim, hidden_dim, num_layers and out_dim must be positive")
        if (low is None) ^ (high is None):
            raise ValueError("pass both low and high, or neither")
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.out_dim = out_dim
        self.head_gain = head_gain

        self.scaler = nn.Identity() if low is None else InputScaler(low, high)
        if isinstance(self.scaler, InputScaler) and self.scaler.low.numel() != in_dim:
            raise ValueError(f"low/high need {in_dim} entries, got {self.scaler.low.numel()}")
        self.embed = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList(nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers))
        self.head = nn.Linear(hidden_dim, out_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Random-feature embedding, Xavier-normal blocks, head scaled by ``head_gain``.

        The embedding gets a larger gain and biases that spread the transition points of
        its units over the input box. With small weights and zero biases every unit bends
        at the centre of the box, and narrow features (the elbow of the value function
        around ``w = a``) are learned very slowly.
        """
        nn.init.xavier_normal_(self.embed.weight, gain=_EMBED_GAIN)
        with torch.no_grad():
            reach = self.embed.weight.norm(dim=1)
            self.embed.bias.uniform_(-1.0, 1.0).mul_(reach)
        for block in self.blocks:
            nn.init.xavier_normal_(block.weight)
            nn.init.zeros_(block.bias)
        nn.init.xavier_normal_(self.head.weight, gain=self.head_gain)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: Tensor, film_params: FiLMParams | None = None) -> Tensor:
        """Map ``(B, in_dim)`` to ``(B, out_dim)``."""
        z = silu(self.embed(self.scaler(x)))
        if film_params is None:
            for block in self.blocks:
                z = z + silu(block(z))
        else:
            if len(film_params) != self.num_layers:
                raise ValueError(
                    f"expected {self.num_layers} (gamma, beta) pairs, got {len(film_params)}"
                )
            for block, (gamma, beta) in zip(self.blocks, film_params):
                z = z + silu((1.0 + gamma) * block(z) + beta)
        return self.head(z)


class ModifiedMLP(FiLMModifiedMLP):
    """The unconditioned residual SiLU MLP (see the module docstring)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 4,
        out_dim: int = 1,
        low: Sequence[float] | Tensor | None = None,
        high: Sequence[float] | Tensor | None = None,
        head_gain: float = 0.1,
    ) -> None:
        super().__init__(in_dim, hidden_dim, num_layers, out_dim, low, high, head_gain)

    def forward(self, x: Tensor) -> Tensor:  # type: ignore[override]
        """Map ``(B, in_dim)`` to ``(B, out_dim)``."""
        return super().forward(x)


__all__ = ["FiLMModifiedMLP", "InputScaler", "ModifiedMLP"]
