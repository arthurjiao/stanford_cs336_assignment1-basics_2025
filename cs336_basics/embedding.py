import torch
from torch import Tensor, einsum
from torch.nn import Module
# from einops import einsum
import math

class Embedding(Module):
    def __init__(self, number_embeddings, embedding_dims, device = None, dtype= None):
        super().__init__()

        params = torch.empty(number_embeddings, embedding_dims)
        self.device = device
        if dtype is not None:
            params=params.to(dtype)
        if device is not None:
            params=params.to(device)
        torch.nn.init.trunc_normal_(params, mean = 0, std = 1/math.sqrt(embedding_dims))
        self.weights = torch.nn.Parameter(params)

    def forward(self, token_ids: Tensor):
        if self.device is not None:
            token_ids=token_ids.to(self.device)

        return self.weights[token_ids]