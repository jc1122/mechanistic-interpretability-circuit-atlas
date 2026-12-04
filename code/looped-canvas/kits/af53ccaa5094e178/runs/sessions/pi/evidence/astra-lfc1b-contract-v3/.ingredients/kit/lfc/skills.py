"""Count whole answers or whole chase destinations (not digit accuracy). CPU reporting only."""
from collections import Counter

import numpy as np

if __package__:
    from . import vocab
else:
    import vocab


def whole_answers(correct, kind):
    """One hit per pass and row, never partial credit (including EMPTY answer slots)."""
    return (correct | (kind != 3)).all(axis=-1)


def exact_curve(hits, n, *, pass_gain=True):
    rates = hits / n
    return dict(n=n, exact_count=int(hits[-1]), exact=float(rates[-1]), exact_by_pass=rates.tolist(),
                gain_pp=float(100 * (rates[-1] - rates[0])) if pass_gain else None)


def mark_reads(curve, reads):
    """The longest read is already the curve's exact. Keep the early read for offline re-grading."""
    if reads[-1] != len(curve['exact_by_pass']):
        raise ValueError('clock read outside the scored trajectory')
    curve['exact_pass'] = reads[-1]
    if len(reads) == 2:
        p = reads[0]
        rate = curve['exact_by_pass'][p-1]
        curve['room'] = dict(exact_pass=p, exact=rate, gain_pp=100*(rate-curve['exact_by_pass'][0]))
    return curve


class HopCounts:
    def __init__(self, passes_for=None):
        self.passes_for = passes_for
        self.hits = {}
        self.n = Counter()

    def add(self, tokens, kind, correct):
        """correct: [passes, rows, canvas]. The four questions are shuffled *per row*.

        Do not infer the order or field width from a batch bin (bench mixes bins).
        Read the hop from the question; score all digits of its own destination.
        """
        for row, (tok, k) in enumerate(zip(tokens, kind, strict=True)):
            prompt = tok[k == 1].tolist()
            dest = np.flatnonzero(k == 3).reshape(4, -1)
            width = dest.shape[1]
            fields = np.asarray(prompt[prompt.index(vocab.GET)+1:-1]).reshape(4, 2, width)
            hops = (fields[:, 1] - vocab.DIGITS.start) @ (10 ** np.arange(width)[::-1])
            exact = correct[:, row, dest].all(axis=-1)  # [passes, 4]
            for hop, hit in zip(hops.tolist(), exact.T, strict=True):
                if self.passes_for is not None:
                    hit = hit[:self.passes_for(hop)]  # same budget across bins for this question
                if hop not in self.hits:
                    self.hits[hop] = np.zeros(len(hit), dtype=np.int64)
                self.hits[hop] += hit
                self.n[hop] += 1

    def report(self, *, pass_gain=True):
        return {str(h): exact_curve(self.hits[h], self.n[h], pass_gain=pass_gain) for h in sorted(self.hits)}
