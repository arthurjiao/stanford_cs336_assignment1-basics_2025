from torch import Tensor, einsum, float32, arange
from jaxtyping import Bool, Float, Int
from torch.nn import Module, ModuleList

from cs336_basics.embedding import Embedding
from cs336_basics.linerar import Linear
from cs336_basics.rmsnorm import RMSNorm
from cs336_basics.transformer import Transformer

def _copy_param(target: Tensor, source: Tensor) -> None:
    """
    Copy `source` into `target` in-place, transposing `source` if that
    is what makes the shapes line up.
    """
    if source.shape == target.shape:
        target.data.copy_(source)
    elif source.T.shape == target.shape:
        target.data.copy_(source.T)
    else:
        raise ValueError(f"Shape mismatch: cannot load parameter of shape {source.shape} "
                         f"into tensor of shape {target.shape}")


class TransformerLM(Module):
    def __init__(self, vocab_size: int, context_length: int, d_model: int, num_layers: int, num_heads: int, d_ff: int,
                 rope_theta: float, device, dtype):
        super().__init__()
        self.embedding = Embedding(vocab_size, d_model,device, dtype)
        self.layers = ModuleList([
            Transformer(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                max_seq_len=context_length,
                theta=rope_theta,
                device=device, dtype=dtype) for _ in range(num_layers)
        ])
        self.norm = RMSNorm(d_model, device=device, dtype=dtype)
        self.linear = Linear(d_model, vocab_size, device=device, dtype=dtype)
        self.context_length = context_length
        self.device = device
        self.dtype = dtype
    def forward(self, x: Tensor):
        b, s = x.shape
        if s > self.context_length:
            raise ValueError(f"seq_len {s} exceeds context_length {self.context_length}")
        if self.device is not None:
            x = x.to(self.device)
        x = self.embedding(x)
        pos = arange(s, device=x.device).unsqueeze(0).expand(b, s)
        for transformer in self.layers:
            x=transformer(x, pos)
        x=self.norm(x)
        logits =self.linear(x)
        return logits
