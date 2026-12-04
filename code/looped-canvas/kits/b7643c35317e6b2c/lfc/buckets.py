def canvas_length(required, max_len, buckets):
    if buckets is None:  # original make_batch API / pre-bucket checkpoint replay
        return max_len
    length = min((b for b in buckets if required <= b <= max_len), default=None)
    if length is None:
        raise ValueError(f'no bucket in {buckets} fits schema length {required} under cap {max_len}')
    return length
