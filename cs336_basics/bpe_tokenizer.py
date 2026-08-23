import os
from multiprocessing import Pool
from typing import List, Dict, Tuple, Iterable, Iterator, Optional, BinaryIO
import pickle
import regex as re
import time
from collections import Counter, defaultdict
from sortedcontainers import SortedDict


class BpeTokenizer:
    def  __init__(self, input_path: str, vocab_size: int, special_tokens: List[str]):
        print("Pre-tokenizing chunks in parallel...")
        start_time = time.time()
        self.search_time = []
        self.merge_time = []

        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        # PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+"""
        # remove the (?!\S) part if it collapses space

        pattern = re.compile(PAT)
        # positions = {tok: i for i, tok in enumerate(special_tokens)}
        # special_tokens.sort(key=lambda x: (x != "\n\n", positions[x]))
        self.vocab_size = vocab_size
        self.word_freq = Counter()
        self.words = []
        self.pair_occurrences = defaultdict(set)
        self.pair_freq = defaultdict(int)
        self.freq_pair = SortedDict()
        self.merges = []
        self.vocab = {}
        self.splits = {}
        self.new_index = 0
        for token in special_tokens:
            self.vocab[self.new_index] = token.encode("utf-8")
            self.new_index += 1
        for x in range(1, 257):
            self.vocab[self.new_index] = bytes([x - 1])
            self.new_index += 1
            chunks = []
        print("start>>>>>>>>>")
        with open(input_path, "rb") as f:
            boundaries = self.find_chunk_boundaries(f, 32, b"<|endoftext|>")
        with open(input_path, "rb") as f:
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                if f.closed:
                    continue
                f.seek(start)
                chunk = f.read(end - start)
                chunks.append((chunk, [t.encode("utf-8") for t in special_tokens], PAT))
        print("process chunks>>>>>>>>>")
        # with Pool(1) as pool:
        #     chunk_result = pool.map(self.process_chunk, chunks)

        # with open(input_path, "r", encoding="utf8") as file:
        #     text = file.read()
        # text_parts = self._split_on_special_tokens(text, special_tokens)
        # for part in text_parts:
        #     if part in special_tokens:
        #         # Skip special tokens during pre-tokenization
        #         continue
        #     else:
        #         # Apply regex pre-tokenization
        #         pretokens = re.findall(PAT, part)
        #         for pretoken in pretokens:
        #             # Convert to tuple of bytes objects (not individual byte values)
        #             byte_tuple = tuple(bytes([b]) for b in pretoken.encode('utf-8'))
        #             self.word_freq[byte_tuple] += 1

        for c in chunks:
            ch = self.process_chunk(c)
            self.word_freq.update(ch)
        print("process chunks complete>>>>>>>>>")
        file_time = time.time()-start_time
        print(f"{file_time} miliseconds are on read, file read complete...")
        for word in self.word_freq.keys():
            self.splits[word] = [c for c in word]
            ps =zip(word[:-1], word[1:])
            for p in ps:
                self.pair_occurrences[p].add(word)
        self.compute_pair_freqs()

    def process_chunk(self, args):
        chunk, special_tokens, PAT= args
        word_freqs=Counter()
        chunk = chunk.replace(b'\r\n', b'\n').replace(b'\r', b'\n')
        text_parts = self._split_on_special_tokens_bytes(chunk, special_tokens)
        for part in text_parts:
            if part in special_tokens:
                # Skip special tokens during pre-tokenization
                continue
            else:
                # Apply regex pre-tokenization
                pretokens = re.findall(PAT.encode("utf-8"), part)
                for pretoken in pretokens:
                    # Convert to tuple of bytes objects (not individual byte values)
                    byte_tuple = tuple(bytes([b]) for b in pretoken)
                    word_freqs[byte_tuple] += 1
        return word_freqs
    def find_chunk_boundaries(
            self,
            file: BinaryIO,
            desired_num_chunks: int,
            split_special_token: bytes,
    ) -> list[int]:
        """
        Chunk the file into parts that can be counted independently.
        May return fewer chunks if the boundaries end up overlapping.
        """
        assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

        # Get total file size in bytes
        file.seek(0, os.SEEK_END)
        file_size = file.tell()
        file.seek(0)

        chunk_size = file_size // desired_num_chunks

        # Initial guesses for chunk boundary locations, uniformly spaced
        # Chunks start on previous index, don't include last index
        chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
        chunk_boundaries[-1] = file_size

        mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

        for bi in range(1, len(chunk_boundaries) - 1):
            initial_position = chunk_boundaries[bi]
            file.seek(initial_position)  # Start at boundary guess
            while True:
                mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

                # If EOF, this boundary should be at the end of the file
                if mini_chunk == b"":
                    chunk_boundaries[bi] = file_size
                    break

                # Find the special token in the mini chunk
                found_at = mini_chunk.find(split_special_token)
                if found_at != -1:
                    chunk_boundaries[bi] = initial_position + found_at
                    break
                initial_position += mini_chunk_size

        # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
        return sorted(set(chunk_boundaries))


    def compute_pair_freqs(self):
        self.pair_freq.clear()
        for word, freq in self.word_freq.items():
            split = self.splits[word]
            if len(split) == 1:
                continue
            for i in range(len(split) - 1):
                pair = (split[i], split[i + 1])
                self.pair_freq[pair] += freq
        for k,v in self.pair_freq.items():
            s=self.freq_pair.get(v)
            if k[0]== b' t' and k[1]==  b'h':
                print("frequent is : ")
                print(v)
            if s is None:
                self.freq_pair[v] = {k}
            else:
                s.add(k)


    def merge_pair(self, a, b):
        np = []
        for word in self.pair_occurrences[(a,b)]:
            split = self.splits[word]
            freq = self.word_freq[word]

            if len(split) == 1:
                # del self.freq_pair[split[0]]
                continue
            i = 0
            while i < len(split) - 1:
                if split[i] == a and split[i + 1] == b:

                    if i>0:
                        oldpair1 = (split[i-1], a)
                        newpair1 = (split[i-1], a + b)
                        np.append((newpair1,word))
                        if self.pair_freq[oldpair1] <= freq:
                            self.freq_pair[self.pair_freq[oldpair1]].remove(oldpair1)
                            if len(self.freq_pair[self.pair_freq[oldpair1]]) ==0:
                                del self.freq_pair[self.pair_freq[oldpair1]]
                            del self.pair_freq[oldpair1]

                        else:

                            self.freq_pair[self.pair_freq[oldpair1]].remove(oldpair1)
                            if len(self.freq_pair[self.pair_freq[oldpair1]]) ==0:
                                del self.freq_pair[self.pair_freq[oldpair1]]
                            self.pair_freq[oldpair1] -= freq

                            if self.pair_freq[oldpair1]!= 0 and self.freq_pair.get(self.pair_freq[oldpair1]) is None:
                                self.freq_pair[self.pair_freq[oldpair1]] = {oldpair1}
                            elif self.pair_freq[oldpair1] != 0:
                                self.freq_pair[self.pair_freq[oldpair1]].add(oldpair1)
                        f0 = self.pair_freq.get(newpair1)
                        s0=self.freq_pair.get(f0)
                        if s0 is not None:
                            s0.remove(newpair1)
                            if len(s0) == 0:
                                del self.freq_pair[f0]
                        self.pair_freq[newpair1] += freq
                        f1 = self.pair_freq.get(newpair1)
                        s1 = self.freq_pair.get(f1)
                        if s1 is not None:
                            s1.add(newpair1)
                        else:
                            self.freq_pair[f1] = {newpair1}
                        if self.freq_pair.get(self.pair_freq[newpair1]) is None:
                            self.freq_pair[self.pair_freq[newpair1]] = {newpair1}
                        else:
                            self.freq_pair[self.pair_freq[newpair1]].add(newpair1)
                    oldpair2 = (a,b)

                    if self.pair_freq[oldpair2] <= freq:
                        self.freq_pair[self.pair_freq[oldpair2]].remove(oldpair2)
                        if len(self.freq_pair[self.pair_freq[oldpair2]]) == 0:
                            del self.freq_pair[self.pair_freq[oldpair2]]
                        del self.pair_freq[oldpair2]
                    else:
                        self.freq_pair[self.pair_freq[oldpair2]].remove(oldpair2)
                        if len(self.freq_pair[self.pair_freq[oldpair2]]) == 0:
                            del self.freq_pair[self.pair_freq[oldpair2]]
                        self.pair_freq[oldpair2] -= freq
                        if self.pair_freq[oldpair2]!= 0 and self.freq_pair.get(self.pair_freq[oldpair2]) is None:
                            self.freq_pair[self.pair_freq[oldpair2]] = {oldpair2}
                        elif self.pair_freq[oldpair2] != 0:
                            self.freq_pair[self.pair_freq[oldpair2]].add(oldpair2)


                    if i+2 < len(split):
                        oldpair3 = ( b, split[i + 2])
                        if self.pair_freq[oldpair3] <= freq:
                            self.freq_pair[self.pair_freq[oldpair3]].remove(oldpair3)
                            if len(self.freq_pair[self.pair_freq[oldpair3]]) == 0:
                                del self.freq_pair[self.pair_freq[oldpair3]]
                            del self.pair_freq[oldpair3]
                        else:
                            self.freq_pair[self.pair_freq[oldpair3]].remove(oldpair3)
                            if len(self.freq_pair[self.pair_freq[oldpair3]]) == 0:
                                del self.freq_pair[self.pair_freq[oldpair3]]
                            self.pair_freq[oldpair3] -= freq
                            if self.pair_freq[oldpair3]!= 0 and self.freq_pair.get(self.pair_freq[oldpair3]) is None:
                                self.freq_pair[self.pair_freq[oldpair3]] = {oldpair3}
                            elif self.pair_freq[oldpair3]!= 0:
                                self.freq_pair[self.pair_freq[oldpair3]].add(oldpair3)
                        newpair2 = ( a + b, split[i+2])
                        np.append((newpair2,word))
                        f0 = self.pair_freq.get(newpair2)
                        s0=self.freq_pair.get(f0)
                        if s0 is not None:
                            s0.remove(newpair2)
                            if len(s0) == 0:
                                del self.freq_pair[f0]
                        self.pair_freq[newpair2] += freq
                        f1 = self.pair_freq.get(newpair2)
                        s1 = self.freq_pair.get(f1)
                        if s1 is not None:
                            s1.add(newpair2)
                        else:
                            self.freq_pair[f1] = {newpair2}

                        if self.freq_pair.get(self.pair_freq[newpair2]) is None:
                            self.freq_pair[self.pair_freq[newpair2]] = {newpair2}
                        else:
                            self.freq_pair[self.pair_freq[newpair2]].add(newpair2)

                    split = split[:i] + [a + b] + split[i + 2:]
                else:
                    i += 1



            self.splits[word] = split
        for n, word in np:
            self.pair_occurrences[n].add(word)



    def train_bpe(self):
        self.train_start_time = time.time()

        while len(self.vocab) < self.vocab_size and self.pair_freq:
            start = time.time()
            # self.compute_pair_freqs()
            best_pair = ""
            max_freq = (0, None)
            freq = self.freq_pair.peekitem(-1)[0]
            for pair in self.freq_pair[freq]:
                if max_freq[1] is None or (freq == max_freq[0] and pair > max_freq[1]) or max_freq[0] < freq:
                    best_pair = pair
                    max_freq = (freq, pair)
            # for pair, freq in self.pair_freq.items():
            #     if max_freq[1] is None or (freq == max_freq[0] and pair > max_freq[1]) or max_freq[0] < freq:
            #         best_pair = pair
            #         max_freq = (freq, pair)
            search = time.time()
            self.search_time.append(search - start)
            if max_freq[1] is None or max_freq[0] ==0:
                break
            self.merge_pair(*best_pair)
            self.merges.append(best_pair)
            self.vocab[self.new_index]=(best_pair[0] + best_pair[1])
            self.new_index +=1
            merge_time = time.time()
            self.merge_time.append(merge_time - search)
            i = self.vocab_size-len(self.vocab)
            if i%200 == 0:
                print(f"{i} round is left")
                stime = sum(self.search_time)
                mtime = sum(self.merge_time)
                print(f"{stime} seconds are in search")
                print(f"{mtime} seconds are in merge")

        return self.vocab, self.merges

    def _split_on_special_tokens(self, text: str, special_tokens: List[str]) -> List[str]:
        """Split text on special tokens to prevent merging across boundaries."""
        if not special_tokens:
            return [text]

        # Create regex pattern with escaped special tokens
        import re as builtin_re
        pattern = "|".join(builtin_re.escape(token) for token in special_tokens)

        # Split but keep the separators
        parts = builtin_re.split(f"({pattern})", text)

        # Filter out empty strings
        return [part for part in parts if part]
    def _split_on_special_tokens_bytes(self, text: bytes, special_tokens: List[bytes]) -> List[bytes]:
        """Split text on special tokens to prevent merging across boundaries."""
        if not special_tokens:
            return [text]

        # Create regex pattern with escaped special tokens
        import re as builtin_re
        pattern = b"|".join(builtin_re.escape(token) for token in special_tokens)
        # Split but keep the separators
        parts = re.split(b"(" + pattern + b")", text)
        # Filter out empty strings
        return [part for part in parts if part]