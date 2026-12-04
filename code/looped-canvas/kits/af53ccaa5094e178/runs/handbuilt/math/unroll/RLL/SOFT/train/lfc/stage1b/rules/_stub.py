"""Assembly example, NOT a repairing rule. Ignored by discovery.
One private head, one value lane (fixed EQ indicator), no GELUs or logit write.
Replace the no-op port with a grounded repair and document its cost and gate.
"""


def compile(ctx):
    from lfc import vocab as V
    from lfc.handbuilt.single.general_compiler import ONE, PROMPT, token

    h = ctx.head('prompt EQ')
    h.q[7], h.k[7] = 100 * ONE, PROMPT + token([V.EQ])
    signal = h.read(token([V.EQ]))
    return {'skills': ['copy'], 'lanes': {'eq': signal}}


def check(canvas):
    from lfc.stage1b.checkers import compile_row

    if canvas['skill'] != 'copy':
        raise ValueError('not a copy row')
    return compile_row('copy', canvas['tokens'], canvas['kind']).check(canvas['writable']).violations
