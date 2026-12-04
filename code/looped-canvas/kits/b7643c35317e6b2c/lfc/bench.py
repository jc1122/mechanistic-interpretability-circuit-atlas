import hashlib

SPLIT_BASE_SEEDS = {"val": 1_000_003, "test": 2_000_003, "ood": 3_000_003}

def split_seed(task: str, split: str) -> int:
    if split not in SPLIT_BASE_SEEDS:
        raise ValueError(f"unknown eval split {split!r}")
    h = int.from_bytes(hashlib.blake2b(f"{task}:{split}".encode(), digest_size=4).digest(), "little")
    return SPLIT_BASE_SEEDS[split] + (h % 900_000)
