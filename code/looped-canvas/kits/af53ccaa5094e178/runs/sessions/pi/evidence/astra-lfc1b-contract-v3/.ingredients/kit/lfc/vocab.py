"""LFC wire IDs. Append new symbols; do not reorder existing ones."""
from itertools import permutations

VOCAB: list[str] = ["PAD", "MASK", "EMPTY", "GROW", "BOS", "EQ"]
PAD, MASK, EMPTY, GROW, BOS, EQ = range(len(VOCAB))


def _reserve(names) -> range:
    start = len(VOCAB)
    VOCAB.extend(names)
    return range(start, len(VOCAB))


THOUGHT = _reserve(f"thought:{i:03d}" for i in range(256))
PLUS, = _reserve(["+"])
DIGITS = _reserve(map(str, range(10)))  # also encode node names and hop counts in chase
GET, = _reserve(["GET"])
# Lexicographic rank, exactly as in the public S5 contract, rebased to LFC IDs.
PERMS = tuple(permutations(range(5)))
S5 = _reserve("s5:" + "".join(str(x + 1) for x in p) for p in PERMS)
# P0 tasks share the alphabet but not the instruction: in a mixture, the
# same string must not be an identical prompt with two different answers.
COPY, = _reserve(["COPY"])
LETTERS = _reserve("abcdefghij")
REVERSE, = _reserve(["REVERSE"])
Z60 = _reserve(f"z60:{i}" for i in range(60))  # additive residues; 0 = identity
# Contextual tags after BOS; reuse IDs so old checkpoints keep their exact vocabulary.
DYCK, COUNT, SORT, BIND = LETTERS[:4]
OPENS, CLOSES = LETTERS[4:6], LETTERS[6:8]  # e/g = (), f/h = []
TASK_IDS: dict[str, range] = {
    "add": range(PLUS, DIGITS.stop),
    "s5": S5,
    "chase": range(DIGITS.start, GET + 1),
    "copy": range(COPY, LETTERS.stop),
    "reverse": range(LETTERS.start, REVERSE + 1),
    "mul": DIGITS,
    "z60": Z60,
    "s5_table": range(GET, S5.stop),
    "z60_table": range(GET, Z60.stop),
    "add_table": range(DIGITS.start, GET + 1),
    "isa": range(DIGITS.start, LETTERS.start + 8),  # v1 tags a..h; v2 reuses 0..2 in opcode position
    "dyck": range(DIGITS.start, CLOSES.stop),
    "count": range(DIGITS.start, LETTERS.stop),
    "sort": range(DIGITS.start, SORT + 1),
    "bind": range(DIGITS.start, BIND + 1),
}


def size() -> int:
    return len(VOCAB)
