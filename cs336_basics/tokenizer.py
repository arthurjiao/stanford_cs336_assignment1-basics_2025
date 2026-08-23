import pickle
from typing import List, Iterable

import regex as re


class Tokenizer:
    def  __init__(self, vocab, merges, special_tokens: List[str]|None = None):
        self.PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        self.vocab = vocab
        self.merges = set(merges)
        self.special_tokens = special_tokens
        self.inverse_vocab = {vocab[k]:k for k in vocab}
        self.pair_rank = {}
        if merges is not None:
            for rank, merge in enumerate(merges):
                self.pair_rank[merge] = rank

    def _split_on_special_tokens(self, text: str, special_tokens: List[str]) -> List[str]:
        """Split text on special tokens to prevent merging across boundaries."""
        if not special_tokens:
            return [text]

        # Create regex pattern with escaped special tokens
        import re as builtin_re
        escaped = sorted(
            (builtin_re.escape(st) for st in special_tokens),
            key=len,
            reverse=True  # longer tokens first
        )
        # escaped = [builtin_re.escape(st) for st in special_tokens]
        pattern = f"({'|'.join(escaped)})"
        parts = builtin_re.split(pattern, text)

        # Filter out empty strings
        return [part for part in parts if part != ""]

    def apply_bpe(self, token_bytes: bytes) -> list[bytes]:
        """
        Apply Byte Pair Encoding (BPE) to a UTF-8 byte sequence.
        Returns a list of merged tokens (bytes) that should all exist in vocab.
        """
        # Start as a list of individual byte symbols
        symbols = [bytes([b]) for b in token_bytes]

        # Keep merging until no more merges can be applied
        while True:
            pairs = [(symbols[i], symbols[i + 1]) for i in range(len(symbols) - 1)]
            # Find merge candidate with lowest rank
            min_rank = float("inf")
            merge_index = None
            for i, pair in enumerate(pairs):
                if pair in self.pair_rank:  # self.pair_rank maps pair->rank from merges.txt
                    rank = self.pair_rank[pair]
                    if rank < min_rank:
                        min_rank = rank
                        merge_index = i
            if merge_index is None:
                break  # no more merges possible

            # Merge at the found index
            merged = symbols[merge_index] + symbols[merge_index + 1]
            symbols = symbols[:merge_index] + [merged] + symbols[merge_index + 2:]

        return symbols
    def encode(self, text:str) -> list[int]:
        text_parts = self._split_on_special_tokens(text, self.special_tokens)
        out= []
        for part in text_parts:
            if self.special_tokens is not None and  part in self.special_tokens:
                # Skip special tokens during pre-tokenization
                ind = self.inverse_vocab.get(part.encode("utf-8"), -1)
                if ind is not None:  # include index 0
                    out.append(ind)
                else:
                    # optional: handle unknown token
                    # either skip, or append a special <unk> token if you have one
                    out.append(self.inverse_vocab[b"<|unk|>"])
            else:
                # Apply regex pre-tokenization
                pretokens = re.findall(self.PAT, part)
                # token_bytes = [t.encode("utf-8") for t in pretokens]
                # encoded = [self.inverse_vocab[b] for b in token_bytes]
                for token in pretokens:
                    # # Turn into raw bytes
                    # token_b = token.encode("utf-8")
                    # # Break into single-byte symbols (these should all be in vocab)
                    # symbols = [bytes([b]) for b in token_b]
                    # Apply BPE merges on symbols (pseudo-code, you probably already have merge logic)
                    bpe_tokens = self.apply_bpe(token.encode("utf-8"))
                    # Map to vocab ids
                    out.extend(self.inverse_vocab[b] for b in bpe_tokens)
                # while len(encoded) >=2:
                #     merge_tokens = []
                #     for i in range(len(encoded)-1):
                #         if tuple(token_bytes[i:i+2]) in self.merges:
                #             merge_tokens.append(i)
                #     if len(merge_tokens) == 0:
                #         break
                #     merge_id = min(merge_tokens)
                #     merge_token = token_bytes[merge_id]+ token_bytes[merge_id+1]
                #     encoded = encoded[:merge_id] + [self.inverse_vocab[merge_token]] + encoded[2 + merge_id:]
                #     token_bytes = token_bytes[:merge_id] + [merge_token] + token_bytes[2 + merge_id:]
                # out.extend(encoded)

        return out

    def encode_iterable(self, iter: Iterable[str]) -> Iterable[int]:
        for text in iter:
            yield from self.encode(text)

    def decode(self,ids:list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids if i in self.vocab).decode("utf-8", errors="replace")


    def from_files(cls, vocab_input_path: str, merge_input_path: str, special_tokens:list[str] | None = None):
        vocab={}
        with open(vocab_input_path, "rb") as f:
            vocab = pickle.load(f)
        with open(merge_input_path, "rb") as f:
            merge =pickle.load(f)
        return vocab, merge, special_tokens
