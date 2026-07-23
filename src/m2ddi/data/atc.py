from __future__ import annotations

from dataclasses import dataclass, field


def expand_atc(code: str, levels: int = 5) -> tuple[str, ...]:
    """Expand a WHO ATC code into A, A10, A10B, A10BA, A10BA02-style levels."""
    normalized = code.strip().upper().replace(" ", "")
    lengths = (1, 3, 4, 5, 7)
    if not normalized or len(normalized) not in lengths:
        raise ValueError(f"Invalid ATC code: {code!r}")
    available = tuple(normalized[:n] for n in lengths if n <= len(normalized))
    if len(available) > levels:
        return available[:levels]
    return available + tuple("<PAD>" for _ in range(levels - len(available)))


@dataclass
class ATCVocabulary:
    token_to_id: dict[str, int] = field(default_factory=lambda: {"<PAD>": 0})

    def fit(self, codes_by_drug: dict[str, list[str]], levels: int = 5) -> None:
        tokens = {
            token
            for codes in codes_by_drug.values()
            for code in codes
            for token in expand_atc(code, levels)
        }
        self.token_to_id = {"<PAD>": 0, **{token: i + 1 for i, token in enumerate(sorted(tokens - {"<PAD>"}))}}

    def encode(self, codes: list[str], max_codes: int, levels: int = 5) -> list[list[int]]:
        result = [[-1] * levels for _ in range(max_codes)]
        for index, code in enumerate(sorted(set(codes))[:max_codes]):
            result[index] = [self.token_to_id[token] for token in expand_atc(code, levels)]
        return result

