import numpy as np

def book():
    """Two complementary physical encodings per issue. Frame roles distinguish them."""
    from lfc import vocab as V
    assert V.size()==466
    # Do not use the payload HALT IR or issue a PAD/MASK. Keep the two sets
    # of FETCH encodings disjoint so both rows can address the same word.
    skip={0,1,464,465,*range(193,203),*(n%155+155*j for n in (107,258,259) for j in range(3))}
    ids=iter(i for i in range(466) if i not in skip)
    take=lambda n:np.array([next(ids) for _ in range(n)])
    d={'fetch':take(64)}
    for op in ('put','ldi','add','cmp','sti'):d[op]=take(60).reshape(6,10)
    d.update(call=take(64),ret=take(1),nop=take(1),halt=take(10))
    return d
