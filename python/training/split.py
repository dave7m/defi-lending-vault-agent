from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")


def time_split(
    items: list[T],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[list[T], list[T], list[T]]:
    if not items:
        return [], [], []

    total = len(items)

    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-9:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train = items[:train_end]
    val = items[train_end:val_end]
    test = items[val_end:]

    return train, val, test