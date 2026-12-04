"""Runtime excerpt: machine-state IDs. Only the order of the SOLO names is used."""
from ... import vocab as V

SOLO = ('W_CP', 'W_AD', 'W_CM', 'W_ST', 'PW', 'NOP', 'RT', 'HL', 'CN')
CLASS = {'CP': 0, 'LI': 1, 'AD': 2, 'CM': 3, 'ST': 4}

class Tok:
    """Machine-state token families, all from the THOUGHT range."""
    def __init__(self):
        free = iter(V.THOUGHT)

        def take(n):
            return [next(free) for _ in range(n)]
        self.D = list(V.DIGITS)
        self.I = take(64)
        self.OA = dict(zip([(k, a) for k in range(5) for a in range(6)], take(30)))
        self.S = dict(zip(SOLO, take(len(SOLO))))
        self.V, self.OBR, self.OBM, self.PTR, self.DX = take(10), take(6), take(6), take(10), take(10)
        self.FL, self.Q = take(2), take(6)
        self.used = next(free)  # first free THOUGHT id

    def names(self):
        out = {t: f'D{d}' for d, t in enumerate(self.D)}
        out.update({t: f'I{i}' for i, t in enumerate(self.I)})
        cls = {v: k for k, v in CLASS.items()}
        out.update({t: f'OA_{cls[k]}({a})' for (k, a), t in self.OA.items()})
        out.update({t: n for n, t in self.S.items()})
        for name in ('V', 'OBR', 'OBM', 'PTR', 'DX', 'FL', 'Q'):
            out.update({t: f'{name}{y}' for y, t in enumerate(getattr(self, name))})
        out.update({V.EMPTY: 'EMPTY', V.MASK: 'MASK', V.PAD: 'PAD'})
        return out
