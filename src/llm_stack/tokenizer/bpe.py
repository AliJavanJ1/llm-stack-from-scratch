from math import ceil
import os
import pickle
import regex as re
import multiprocessing
from functools import lru_cache, partial
from collections import Counter, defaultdict
import time
import heapq
import logging
from typing import cast
from collections.abc import Iterable, Iterator
from itertools import chain

logger = logging.getLogger(__name__)

# PAT = re.compile(
#     r""" ?+(?:\p{L}++|\p{N}++)|'(?:[sdmt]|ll|ve|re)| ?+[^\s\p{L}\p{N}]++|\s+(?!\S)|\s+""",
#     flags=re.VERSION1
# )
PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
ALWAYS_RIGHT_SUB_PAT_REVERSE = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+(?!\p{L}|\Z)| ?\p{N}+(?!\p{N}|\Z)""", flags=re.REVERSE)

# max heap with lazy delete for pair counts
class ReverseOrderPair:
    def __init__(self, pair: tuple[bytes, bytes]):
        self.pair = pair
    
    def __lt__(self, other: "ReverseOrderPair"):
        return other.pair.__lt__(self.pair)
    
    
class PairCountsLazyMaxHeap:
    def __init__(self, pair_counts: Counter):
        self.__pair_counts = pair_counts
        self.heap: list[tuple[int, ReverseOrderPair]] = [(-count, ReverseOrderPair(pair)) for pair, count in pair_counts.items()]
        heapq.heapify(self.heap)
        
    def push(self, pair: tuple[bytes, bytes], count: int):
        heapq.heappush(self.heap, (-count, ReverseOrderPair(pair)))
        
    def pop(self):
        while True:
            item = heapq.heappop(self.heap)
            count = -item[0]
            pair = item[1].pair
            if pair in self.__pair_counts and self.__pair_counts[pair] == count:
                return pair  


def find_chunk_boundaries(
    input_path: str | os.PathLike,
    desired_chunk_size_in_mb: int,
    split_special_tokens_list: list[bytes],
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_tokens_list, list), "Must represent special tokens as a list of bytestrings"
    for split_special_token in split_special_tokens_list:
        assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"
    
    # prepare special tokens split pattern
    no_special_token = len(split_special_tokens_list) == 0
    split_special_tokens_sorted = sorted(split_special_tokens_list, key=len, reverse=True)
    split_special_tokens_sorted_escaped = list(map(re.escape, split_special_tokens_sorted))
    split_pattern = re.compile(b"|".join(split_special_tokens_sorted_escaped))

    with open(input_path, 'rb') as file:
        # Get total file size in bytes
        file.seek(0, os.SEEK_END)
        file_size = file.tell()
        file.seek(0)

        desired_num_chunks = max(1, ceil(file_size / (desired_chunk_size_in_mb * 2**20)))
        chunk_size = file_size // desired_num_chunks
        
        # No special token edge case:
        if no_special_token:
            return [0, file_size]

        # Initial guesses for chunk boundary locations, uniformly spaced
        # Chunks start on previous index, don't include last index
        chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
        chunk_boundaries[-1] = file_size

        mini_chunk_size = 4096  # Read ahead by 4k bytes at a time
        
        max_token_len = len(split_special_tokens_sorted[0]) # to have a (max_token_len - 1) overlap


        for bi in range(1, len(chunk_boundaries) - 1):
            initial_position = chunk_boundaries[bi]  # Start at boundary guess
            while True:
                file.seek(initial_position)
                mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

                # If EOF, this boundary should be at the end of the file
                if mini_chunk == b"":
                    chunk_boundaries[bi] = file_size
                    break

                # Find the special token in the mini chunk
                match_obj = split_pattern.search(mini_chunk)
                if match_obj is not None:
                    chunk_boundaries[bi] = initial_position + match_obj.start()
                    break
                initial_position += mini_chunk_size - max_token_len + 1

        # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
        return sorted(set(chunk_boundaries))

def pre_tokenize_from_file(
    boundary: tuple[int, int], 
    input_path: str | os.PathLike, 
    split_pattern: re.Pattern[str] | None
) -> Counter[bytes]:
    start, end = boundary
    with open(input_path, "rb") as file:
        file.seek(start)
        text = file.read(end - start).decode("utf-8", errors="ignore")
    pre_tokenization_counter: Counter[str] = Counter()
    for chunk in split_pattern.split(text) if split_pattern else (text, ):
        pre_tokenization_counter.update(PAT.findall(chunk))
    
    return Counter({key.encode("utf-8"): value for key, value in pre_tokenization_counter.items()})

def train_bpe(input_path: str | os.PathLike, vocab_size: int, special_tokens: list[str]) -> dict:
    """trains bpe optimally using multiprocessing on a large file and returns the vocab and merges

    Args:
        input_path (str): path of a text file (corpus)
        vocab_size (int): number of merges + initial bytes (256) + number of special tokens
        special_tokens (list[str]): special tokens will act as hard boundaries aginst merege during bpe training

    Returns:
        dict: {"vocab": dict[int, bytes], "merges": list[tuple[bytes, bytes]]}
    """
    
    # Calculate the boundaries
    before_find_chuncks_checkpoint = time.perf_counter()
    special_tokens = list(dict.fromkeys(special_tokens)) # removes repeatd items
    special_tokens_bytes = list(map(lambda st: st.encode("utf-8"), special_tokens))
    boundaries = find_chunk_boundaries(input_path, 10, special_tokens_bytes)
    after_find_chuncks_checkpoint = time.perf_counter()
    logger.info(f"Finding boundries time: {after_find_chuncks_checkpoint - before_find_chuncks_checkpoint}s")
    
    # Calculate the pre-tokenization data using multiprocessing based on boundaries
    before_pre_tokenization_checkpoint = time.perf_counter()
    
    if len(special_tokens) > 0:
        special_tokens_sorted = sorted(special_tokens, key=len, reverse=True)
        special_tokens_sorted_escaped = list(map(re.escape, special_tokens_sorted))
        split_pattern = re.compile("|".join(special_tokens_sorted_escaped))
    if len(boundaries) == 2:
        pre_tokenization_counter = pre_tokenize_from_file((boundaries[0], boundaries[1]), input_path, split_pattern)
    else:
        start_end_boundaries = zip(boundaries[:-1], boundaries[1:])
        
        with multiprocessing.Pool(os.cpu_count()) as pool:
            pre_tokenization_counter = Counter()
            for counter in pool.imap_unordered(partial(pre_tokenize_from_file, input_path=input_path, split_pattern=split_pattern), start_end_boundaries):
                pre_tokenization_counter.update(counter)
    
    pre_tokenization_key_to_touple = dict()
    for key in pre_tokenization_counter:
        pre_tokenization_key_to_touple[key] = tuple(bytes([b]) for b in key)
    after_pre_tokenization_checkpoint = time.perf_counter()
    logger.info(f"Calculating pre-tokenization data time: {after_pre_tokenization_checkpoint - before_pre_tokenization_checkpoint}s")
    
    before_calculating_cache_checkpoint = time.perf_counter()
    # Caching of pair to key set for speedup   
    pair_to_key_set: defaultdict[tuple[bytes, bytes], set[bytes]] = defaultdict(set)
    pair_counts = Counter()  
    
    # prefilling pair counts and pair to key set data 
    for key, key_touple in pre_tokenization_key_to_touple.items():
        for i in range(len(key_touple) - 1):
            pair = (key_touple[i], key_touple[i + 1])
            pair_counts[pair] += pre_tokenization_counter[key]
            pair_to_key_set[pair].add(key)
            
    pair_counts_heap = PairCountsLazyMaxHeap(pair_counts)
        
    after_calculating_cache_checkpoint = time.perf_counter()
    logger.info(f"Calculating pair counts and pair to key set dicts time: {after_calculating_cache_checkpoint - before_calculating_cache_checkpoint}s")
    
    # Final
    before_finding_merges_checkpoint = time.perf_counter()
    vocab: dict[int, bytes] = {}
    for i in range(2**8):
        vocab[i] = i.to_bytes()
    for i, value in enumerate(special_tokens_bytes):
        vocab[2**8 + i] = value
    merges: list[tuple[bytes, bytes]] = []
    for i in range(len(vocab), vocab_size):
        # Counts.most_common does not compares keys lexicographically for tie breaking so we use max
        merged_pair = pair_counts_heap.pop()
        merges.append(merged_pair)
        new_token = b"".join(merged_pair)
        vocab[i] = new_token
        touched_pairs = set()
        for key in pair_to_key_set[merged_pair].copy():  
            # Remove all effects of the current key tuple on pair_counts and pair_to_key_set
            old_pairs_in_key_tuple_counter = Counter(zip(pre_tokenization_key_to_touple[key][:-1], pre_tokenization_key_to_touple[key][1:]))
            
            # Recalculate the new key tuple
            old_key_tuple = pre_tokenization_key_to_touple[key]
            new_key_tuple = []
            index = 1
            while index <= len(old_key_tuple):
                if index == len(old_key_tuple):
                    new_key_tuple.append(old_key_tuple[-1])
                    break
                current_pair = (old_key_tuple[index - 1:index + 1])
                if current_pair == merged_pair:
                    new_key_tuple.append(new_token)
                    index += 2
                else:
                    new_key_tuple.append(current_pair[0])
                    index += 1
            pre_tokenization_key_to_touple[key] = tuple(new_key_tuple)
            
            
            # Recalculate the effects of the current new key tuple on pair_counts and pair_to_key_set
            new_pairs_in_key_tuple_counter = Counter(zip(pre_tokenization_key_to_touple[key][:-1], pre_tokenization_key_to_touple[key][1:]))
            for current_pair in new_pairs_in_key_tuple_counter.keys() | old_pairs_in_key_tuple_counter.keys():
                diff = new_pairs_in_key_tuple_counter[current_pair] - old_pairs_in_key_tuple_counter[current_pair]
                if diff == 0:
                    continue
                elif diff > 0:
                    pair_counts[current_pair] += pre_tokenization_counter[key] * diff
                    touched_pairs.add(current_pair)
                    pair_to_key_set[current_pair].add(key)
                elif new_pairs_in_key_tuple_counter[current_pair] == 0:
                    pair_to_key_set[current_pair].discard(key)
                    pair_counts[current_pair] += pre_tokenization_counter[key] * diff
                    if pair_counts[current_pair] > 0:
                        touched_pairs.add(current_pair)
                    else:
                        del pair_counts[current_pair]
                        del pair_to_key_set[current_pair]
                else:
                    pair_counts[current_pair] += pre_tokenization_counter[key] * diff
                    touched_pairs.add(current_pair)
                    
        for touched_pair in touched_pairs:
            if pair_counts[touched_pair] > 0:
                 pair_counts_heap.push(touched_pair, pair_counts[touched_pair])
            
    after_finding_merges_checkpoint = time.perf_counter()
    logger.info(f"Finding merges time: {after_finding_merges_checkpoint - before_finding_merges_checkpoint}s")
    
    return {
        "vocab": vocab,
        "merges": merges
    }
    

class BPETokenizer:
    def __init__(
        self, 
        vocab: dict[int, bytes], 
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None
    ):
        self.vocab = vocab.copy()
        self.vocab_reverse = dict(zip(vocab.values(), vocab.keys()))
        self.valid_vocab_bytes_set = set(map(lambda b: bytes([b]), range(2**8)))
        
        self.merges = merges
        self.merge_to_merged = dict(zip(self.merges, map(b"".join, self.merges)))
        self.merge_to_merge_index = dict(zip(merges, range(len(merges))))
        self.valid_vocab_bytes_set.update(self.merge_to_merged.values())
        
        self.special_tokens = list(dict.fromkeys(special_tokens)) if special_tokens else None
        self.special_tokens = cast(list[str] | None, self.special_tokens)
        self.special_token_to_vocab_ind = dict()
        self.split_pattern: re.Pattern | None = None
        self.reverse_special_token_pattern: re.Pattern | None = None
        self.special_token_overlap_safety = 0
        if self.special_tokens:
            for st in self.special_tokens:
                st_bytes = st.encode("utf-8")
                self.valid_vocab_bytes_set.add(st_bytes)
                if st_bytes not in self.vocab_reverse:
                    vocab_ind = len(self.vocab)
                    self.vocab_reverse[st_bytes] = vocab_ind
                    self.vocab[vocab_ind] = st_bytes
                self.special_token_to_vocab_ind[st] = self.vocab_reverse[st_bytes]
            # special tokens are sorted for matching correctness (longer first)
            special_tokens_sorted = sorted(self.special_tokens, key=len, reverse=True)
            self.special_token_overlap_safety = len(special_tokens_sorted[0]) - 1
            special_tokens_sorted_escaped = list(map(re.escape, special_tokens_sorted))
            base_pattern = '|'.join(special_tokens_sorted_escaped)
            self.split_pattern = re.compile(f"({base_pattern})")
            self.reverse_special_token_pattern = re.compile(base_pattern, flags=re.REVERSE)
        
    @classmethod
    def from_files(
        cls, 
        vocab_filepath: str | os.PathLike, 
        merges_filepath: str | os.PathLike, 
        special_tokens: list[str] | None = None
    ) -> "BPETokenizer":
        with open(vocab_filepath, "rb") as file:
            vocab = pickle.load(file)
        with open(merges_filepath, "rb") as file:
            merges = pickle.load(file)
        return cls(vocab, merges, special_tokens)

    @lru_cache(maxsize= 100_000)
    def __encode_pre_token(self, text: str) -> tuple[int, ...]:
        if not text:
            return ()
        text_in_bytes = text.encode("utf-8")
        if text_in_bytes in self.valid_vocab_bytes_set:
            return (self.vocab_reverse[text_in_bytes], )
        bytes_tuple = tuple(bytes([b]) for b in text_in_bytes)
        sentinel = len(self.merges)
        while len(bytes_tuple) > 1:
            possible_merges = tuple(zip(bytes_tuple[:-1], bytes_tuple[1:]))
            merge_index, merge_loc_in_tuple = min(zip(
                map(lambda m: self.merge_to_merge_index.get(m, sentinel), possible_merges), 
                range(len(possible_merges))
            ))
            if merge_index == sentinel:
                break
            bytes_tuple = bytes_tuple[:merge_loc_in_tuple] + (self.merge_to_merged[self.merges[merge_index]],) + bytes_tuple[merge_loc_in_tuple + 2:]
        return tuple(map(self.vocab_reverse.__getitem__, bytes_tuple))
            

    def encode(self, text: str) -> list[int]:
        return list(chain.from_iterable(map(
            lambda chunk: 
                (self.special_token_to_vocab_ind[chunk], ) if chunk in self.special_token_to_vocab_ind 
                else chain.from_iterable(map(
                    self.__encode_pre_token, 
                    PAT.findall(chunk)
                )),
            self.split_pattern.split(text) if self.split_pattern else (text, )
        )))
    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        prev_text = ""
        for text in iterable:
            new_text = prev_text + text
            match = None
            if self.reverse_special_token_pattern:
                match = self.reverse_special_token_pattern.search(new_text)
            if match:
                chunk = new_text[:match.end()]
                prev_text = new_text[match.end():]
                yield from self.encode(chunk)
                continue
            match = ALWAYS_RIGHT_SUB_PAT_REVERSE.search(new_text, 0, len(new_text) - self.special_token_overlap_safety)
            if match:
                chunk = new_text[:match.end()]
                prev_text = new_text[match.end():]
                yield from self.encode(chunk)
                continue
            prev_text = new_text
        yield from self.encode(prev_text)
            
    def decode(self, ids: list[int]) -> str:
        return b"".join(map(self.vocab.__getitem__, ids)).decode("utf-8", errors="replace")
