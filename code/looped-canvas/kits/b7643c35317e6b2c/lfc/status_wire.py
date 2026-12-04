"""One fixed ABI: [MASK:STATUS] [the original problem]. No Python read of the draft.

STATUS is a public slot role (4, writable, never an answer). It uses the otherwise
unobservable PAD position row. HALTED is the existing ISA microstate HL, *only* at
this address; detecting that vocabulary ID elsewhere would halt ISA one tick early.
"""
import torch.nn.functional as F

from . import vocab as V

STATUS = 4
DONE = V.THOUGHT[101]  # 94 + index('HL') in the machine's singleton family


def attach(tokens, kind):
    return F.pad(tokens,(1,0),value=V.MASK), F.pad(kind,(1,0),value=STATUS)
