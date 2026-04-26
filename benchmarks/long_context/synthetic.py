from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np
import tiktoken


FILLER_CANDIDATES = [
    " the",
    " story",
    " room",
    " river",
    " forest",
    " lantern",
    " quiet",
    " bright",
    " garden",
    " window",
    " market",
    " cloud",
    " silver",
    " maple",
    " velvet",
    " amber",
    " puzzle",
    " engine",
    " signal",
    " spiral",
    " packet",
    " harbor",
    " melody",
    " mirror",
    " winter",
    " summer",
    " thunder",
    " pencil",
    " cobalt",
    " bronze",
]

ANSWER_CANDIDATES = [
    " coral",
    " citrus",
    " velvet",
    " orbit",
    " prism",
    " comet",
    " granite",
    " linen",
    " acorn",
    " maple",
    " cobalt",
    " tulip",
    " opal",
    " quartz",
    " falcon",
    " ember",
    " topaz",
    " lagoon",
    " cedar",
    " raven",
]


def _single_token_pool(encoding: tiktoken.Encoding, candidates: List[str]) -> List[int]:
    pool = []
    for candidate in candidates:
        token_ids = encoding.encode_ordinary(candidate)
        if len(token_ids) == 1:
            pool.append(token_ids[0])
    if not pool:
        raise ValueError("Failed to build a single-token pool from the provided candidates.")
    return pool


@dataclass
class SyntheticExample:
    example_id: str
    task_name: str
    context_length: int
    depth: float
    sequence_ids: List[int]
    answer_start: int
    answer_token_ids: List[int]
    metadata: Dict[str, object]


class TokenizerAdapter:
    def __init__(
        self,
        encode_fn: Callable[[str], List[int]],
        decode_fn: Callable[[List[int]], str],
        name: str,
    ) -> None:
        self._encode_fn = encode_fn
        self._decode_fn = decode_fn
        self.name = name

    def encode_ordinary(self, text: str) -> List[int]:
        return self._encode_fn(text)

    def decode(self, token_ids: List[int]) -> str:
        return self._decode_fn(token_ids)


class SyntheticBenchmarkBuilder:
    def __init__(self, tokenizer_name: str | object) -> None:
        self.encoding = self._resolve_encoding(tokenizer_name)
        self.filler_pool = _single_token_pool(self.encoding, FILLER_CANDIDATES)
        self.answer_pool = _single_token_pool(self.encoding, ANSWER_CANDIDATES)
        self.sep_tokens = self.encoding.encode_ordinary(" ; ")
        self.line_break = self.encoding.encode_ordinary("\n")

    @staticmethod
    def _resolve_encoding(tokenizer_name: str | object):
        if hasattr(tokenizer_name, "encode_ordinary") and hasattr(tokenizer_name, "decode"):
            return tokenizer_name

        if hasattr(tokenizer_name, "encode") and hasattr(tokenizer_name, "decode"):
            tokenizer = tokenizer_name

            def encode_fn(text: str) -> List[int]:
                try:
                    return tokenizer.encode(text, add_special_tokens=False)
                except TypeError:
                    return tokenizer.encode(text)

            def decode_fn(token_ids: List[int]) -> str:
                try:
                    return tokenizer.decode(token_ids, clean_up_tokenization_spaces=False)
                except TypeError:
                    return tokenizer.decode(token_ids)

            name = getattr(tokenizer, "name_or_path", tokenizer.__class__.__name__)
            return TokenizerAdapter(encode_fn, decode_fn, name)

        if not isinstance(tokenizer_name, str):
            raise TypeError("tokenizer_name must be a tokenizer string or an adapter-like object.")

        try:
            return tiktoken.get_encoding(tokenizer_name)
        except ValueError:
            return tiktoken.encoding_for_model(tokenizer_name)

    def _sample_tokens(self, pool: List[int], count: int, rng: np.random.Generator) -> List[int]:
        if count <= 0:
            return []
        return rng.choice(pool, size=count, replace=True).tolist()

    def _fit_with_fillers(
        self,
        total_length: int,
        fixed_prefix: List[int],
        needle_tokens: List[int],
        query_prefix: List[int],
        answer_tokens: List[int],
        depth: float,
        rng: np.random.Generator,
    ) -> tuple[List[int], int]:
        fixed_len = len(fixed_prefix) + len(needle_tokens) + len(query_prefix) + len(answer_tokens)
        filler_budget = total_length - fixed_len
        if filler_budget < 4:
            raise ValueError(f"Total length {total_length} is too short for the current template.")

        pre_target = max(0, int(round(depth * filler_budget)))
        pre_filler = self._sample_tokens(self.filler_pool, pre_target, rng)
        remaining = filler_budget - len(pre_filler)
        post_filler = self._sample_tokens(self.filler_pool, remaining, rng)

        prompt_ids = fixed_prefix + pre_filler + needle_tokens + post_filler + query_prefix
        full_ids = prompt_ids + answer_tokens
        answer_start = len(prompt_ids)
        return full_ids, answer_start

    def build_passkey_example(
        self,
        total_length: int,
        depth: float,
        answer_length: int,
        rng: np.random.Generator,
        example_id: str,
    ) -> SyntheticExample:
        answer_tokens = self._sample_tokens(self.answer_pool, answer_length, rng)
        fixed_prefix = self.encoding.encode_ordinary(" Memorize the key sequence.\n")
        needle_prefix = self.encoding.encode_ordinary(" KEY : ")
        query_prefix = self.encoding.encode_ordinary("\n Query the key.\n KEY : ")
        needle_tokens = needle_prefix + answer_tokens + self.line_break

        sequence_ids, answer_start = self._fit_with_fillers(
            total_length=total_length,
            fixed_prefix=fixed_prefix,
            needle_tokens=needle_tokens,
            query_prefix=query_prefix,
            answer_tokens=answer_tokens,
            depth=depth,
            rng=rng,
        )
        return SyntheticExample(
            example_id=example_id,
            task_name="passkey",
            context_length=total_length,
            depth=depth,
            sequence_ids=sequence_ids,
            answer_start=answer_start,
            answer_token_ids=answer_tokens,
            metadata={"answer_text": self.encoding.decode(answer_tokens)},
        )

    def build_multi_needle_example(
        self,
        total_length: int,
        depth: float,
        answer_length: int,
        num_needles: int,
        rng: np.random.Generator,
        example_id: str,
    ) -> SyntheticExample:
        if num_needles < 2:
            raise ValueError("multi_needle requires at least 2 needles.")

        target_index = int(rng.integers(0, num_needles))
        fixed_prefix = self.encoding.encode_ordinary(" Memorize all slots and return the requested slot.\n")
        query_prefix = self.encoding.encode_ordinary(f"\n Query slot {target_index} .\n SLOT {target_index} : ")

        needle_bank: List[int] = []
        answer_tokens = None
        decoded_slots = {}
        for needle_idx in range(num_needles):
            slot_answer = self._sample_tokens(self.answer_pool, answer_length, rng)
            if needle_idx == target_index:
                answer_tokens = slot_answer
            decoded_slots[str(needle_idx)] = self.encoding.decode(slot_answer)
            slot_prefix = self.encoding.encode_ordinary(f" SLOT {needle_idx} : ")
            needle_bank.extend(slot_prefix + slot_answer + self.sep_tokens)

        if answer_tokens is None:
            raise RuntimeError("Failed to assign the target answer in multi_needle.")

        sequence_ids, answer_start = self._fit_with_fillers(
            total_length=total_length,
            fixed_prefix=fixed_prefix,
            needle_tokens=needle_bank,
            query_prefix=query_prefix,
            answer_tokens=answer_tokens,
            depth=depth,
            rng=rng,
        )
        return SyntheticExample(
            example_id=example_id,
            task_name="multi_needle",
            context_length=total_length,
            depth=depth,
            sequence_ids=sequence_ids,
            answer_start=answer_start,
            answer_token_ids=answer_tokens,
            metadata={
                "target_slot": target_index,
                "answer_text": self.encoding.decode(answer_tokens),
                "slot_map": decoded_slots,
                "num_needles": num_needles,
            },
        )


def build_passkey_example(
    tokenizer_name: str,
    total_length: int,
    depth: float,
    answer_length: int,
    rng: np.random.Generator,
    example_id: str,
) -> SyntheticExample:
    builder = SyntheticBenchmarkBuilder(tokenizer_name)
    return builder.build_passkey_example(total_length, depth, answer_length, rng, example_id)


def build_multi_needle_example(
    tokenizer_name: str,
    total_length: int,
    depth: float,
    answer_length: int,
    num_needles: int,
    rng: np.random.Generator,
    example_id: str,
) -> SyntheticExample:
    builder = SyntheticBenchmarkBuilder(tokenizer_name)
    return builder.build_multi_needle_example(total_length, depth, answer_length, num_needles, rng, example_id)
