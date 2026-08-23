import torch
from torch import Tensor
from torch.nn import Module
import math
from einops import rearrange, einsum

from cs336_basics.attention import Attention
from cs336_basics.linerar import Linear
from cs336_basics.roep import RoEP
from cs336_basics.softmax import Softmax


class MultiHeadAttention(Module):
    def __init__(self, d_model: int, nums_head: int,mask:Tensor = None, theta = None, max_seq_len = None, device = None, dtype = None):
        assert d_model % nums_head == 0
        super().__init__()
        self.theta = theta
        self.device = device
        self.d_model=d_model
        self.nums_head = nums_head
        self.d_k = d_model//nums_head
        self.Q = Linear(d_model, nums_head* self.d_k,device, dtype)
        self.K = Linear(d_model, nums_head* self.d_k, device, dtype)
        self.V = Linear(d_model, nums_head* self.d_k, device, dtype)
        self.O = Linear(d_model, nums_head* self.d_k, device, dtype)
        self.attention = Attention(self.d_k, device)
        self.mask = mask
        if theta is not None:
            self.roep = RoEP(self.theta, self.d_k, max_seq_len, self.device)
        else:
            self.roep = None
        self.softmax = Softmax(dim=-1)



    def forward(self, in_features: Tensor, position : Tensor = None):
        if self.device is not None:
            in_features=in_features.to(self.device)
        seq_length = in_features.shape[-2]

        q= rearrange(self.Q.forward(in_features),"... t (h d) -> ... h t d", h=self.nums_head, d=self.d_k)
        k= rearrange(self.K.forward(in_features),"... t (h d) -> ... h t d", h=self.nums_head, d=self.d_k)
        v = rearrange(self.V.forward(in_features),"... t (h d) -> ... h t d", h=self.nums_head, d=self.d_k)
        if self.roep is not None:
            if position is None:
                pos = torch.arange(seq_length)
            else:
                pos = position
            q = self.roep.forward(q, pos)
            k = self.roep.forward(k, pos)




        # scores = self.softmax.forward(einsum(q,k, "... h t d, ... h s d -> ... h t s"))/math.sqrt(self.d_k)

        if self.mask is None:
            self.mask = torch.tril(torch.ones(seq_length, seq_length, dtype=torch.bool, device=self.device))
            self.mask = self.mask.unsqueeze(0).unsqueeze(0)
        # If the caller provided a mask, it should be broadcastable to "... h t s".
        # If no mask provided, create a causal mask:
        # if mask is None:
        #     seq_len = q.shape[-2]
        #     # causal_mask: shape (t, t) with True for positions to mask (i.e., j > i)
        #     causal_mask = torch.triu(
        #         torch.ones((seq_len, seq_len), dtype=torch.bool, device=in_features.device),
        #         diagonal=1,
        #     )
        #     # this will broadcast to "... h t s"
        #     scores = scores.masked_fill(causal_mask, float("-inf"))
        # else:
        #     # Provided mask assumed 1 for keep, 0 for mask; mask broadcast to scores shape
        #     scores = scores.masked_fill(mask == 0, float("-inf"))

        scores = self.attention.forward(q,k,v,self.mask)
        scores = rearrange(scores, "...  nums_head sequence_length m -> ... sequence_length (nums_head m)")
        scores = self.O.forward(scores)

        return scores


    # def __init__(
    #         self,
    #         d_model: int,
    #         num_heads: int,
    #         max_seq_len: int,
    #         rope_theta: float = 10000.0,
    #         use_rope: bool = True,
    #         device=None,
    #         dtype=None
    # ):
    #     super().__init__()
    #     assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
    #     self.d_model = d_model
    #     self.num_heads = num_heads
    #     self.d_k = d_model // num_heads
    #     self.d_v = self.d_k  # match d_k for simplicity
    #     self.use_rope = use_rope
    #
    #     factory_kwargs = {'device': device, 'dtype': dtype}
    #     self.q_proj, self.k_proj, self.v_proj, self.o_proj = [Linear(d_model, d_model, **factory_kwargs)
    #                                                           for _ in range(4)]
    #     self.attn = Attention(self.d_k)
    #
    #     # Create a causal mask for the attention mechanism
    #     # Shape: (1, 1, max_seq_len, max_seq_len)
    #     mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool, device=device))
    #     self.register_buffer("causal_mask", mask.unsqueeze(0).unsqueeze(0), persistent=False)
    #
    #     if use_rope:
    #         self.rope = RotaryPositionalEmbedding(
    #             theta=rope_theta, d_k=self.d_k, max_seq_len=max_seq_len, device=device)
    #
    #
    # def forward(
    #         self,
    #         x: Float[Tensor, "batch seq_len d_model"],
    #         token_positions: Int[Tensor, "batch seq_len"] | None = None,
    # ) -> Float[Tensor, "batch seq_len d_model"]:
    #     B, S, _ = x.shape
    #
    #     # Project to multi-head Q, K, V
    #     q, k, v = [rearrange(proj(x), "b s (h d) -> b h s d", h=self.num_heads)
    #                for proj in [self.q_proj, self.k_proj, self.v_proj]]
    #
    #     # Apply RoPE to Q and K if enabled
    #     if self.use_rope: q, k = self.rope(q, token_positions), self.rope(k, token_positions)
    #
    #     # Compute attention
    #     out = self.attn(q, k, v, mask=self.causal_mask[..., :S, :S])
    #
    #     # Merge heads and project
    #     out = rearrange(out, "b h s d -> b s (h d)")
    #     return self.o_proj(out)
