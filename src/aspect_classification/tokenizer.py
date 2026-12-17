from __future__ import annotations

from transformers import AutoTokenizer


class TokenizerWrapper:
    def __init__(self, tokenizer_name: str, max_sequence_length: int = 128) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_sequence_length = max_sequence_length

    def encode_batch(self, texts: list[str]):
        return self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_sequence_length,
            return_tensors="pt",
        )
