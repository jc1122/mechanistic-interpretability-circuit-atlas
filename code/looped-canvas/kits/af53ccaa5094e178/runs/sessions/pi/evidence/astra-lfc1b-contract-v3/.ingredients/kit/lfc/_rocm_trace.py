"""Read rocprof SDK CSV (+ JSON copy sizes) or rocprof v1 SQLite/CSV. No torch dependency."""
from collections import Counter, defaultdict
from contextlib import closing
import csv
from dataclasses import asdict, dataclass, field
import json
import math
import re
import sqlite3

BEGIN, END = 'lfc/rocm.begin', 'lfc/rocm.end'
PEAK = 288.0  # decimal GB/s, not Infinity Cache bandwidth
MOVE = re.compile(r'memcpy|memset|copy|clone|contiguous|cast|to_dtype|convert_element_type|index_?select|gather|'
                  r'reorder|transpose|fillbuffer|fill_kernel|fillfunctor', re.I)


@dataclass(frozen=True)
class Kernel:
    name: str
    grid: str
    wg: str
    vgpr: int | None
    sgpr: int | None
    lds: int | None
    scratch: int | None


@dataclass
class Dispatch:
    kernel: Kernel
    start: int
    end: int
    queue: str
    pmc: dict = field(default_factory=dict)
    dispatch_lds: int | None = None  # packet group_segment_size, includes dynamic shared
    wave: int | None = None


@dataclass
class Trace:
    kernels: list
    copies: list  # (domain/name, payload bytes or None). API, kernel and DMA are separate views.
    agent: dict = field(default_factory=dict)


def _int(row, *keys):
    for key in keys:
        if row.get(key) not in ('', None):
            return int(row[key])
    return None


def rows(path):
    if path.is_file():
        with path.open(newline='') as f:
            yield from csv.DictReader(f)


def bounds(marks):
    begins, ends = ([ts for name, ts in marks if name == k] for k in (BEGIN, END))
    if len(begins) != 1 or len(ends) != 1 or ends[0] <= begins[0]:
        raise ValueError(f'expected one ROCtx window in worker process, got {begins}, {ends}')
    return begins[0], ends[0]


def read_v3(folder, pid, events=()):
    # -o r%pid%: never mix a compiler helper's dispatch IDs with the fit process.
    # Some versions put a single PMC pass in pmc_1/.
    marks = list(folder.rglob(f'r{pid}_marker_api_trace.csv'))
    if len(marks) != 1:
        raise ValueError(f'expected one marker trace for pid {pid} in {folder}, got {marks}')

    def path(suffix):
        return marks[0].with_name(f'r{pid}_{suffix}')

    lo, hi = bounds([(r['Function'], int(r['Start_Timestamp'])) for r in rows(path('marker_api_trace.csv'))
                     if int(r['Process_Id']) == pid])

    def inside(r):
        return lo <= int(r['Start_Timestamp']) <= int(r['End_Timestamp']) <= hi

    def dims(r, key):
        return 'x'.join(r[key + '_' + axis] for axis in 'XYZ')

    def dispatch_id(r):
        return r['Agent_Id'], r['Queue_Id'], r['Dispatch_Id']

    kernels = {}
    for r in rows(path('kernel_trace.csv')):
        if inside(r):
            key = Kernel(r['Kernel_Name'], dims(r, 'Grid_Size'), dims(r, 'Workgroup_Size'),
                         _int(r, 'VGPR_Count'), _int(r, 'SGPR_Count'), _int(r, 'LDS_Block_Size'), _int(r, 'Scratch_Size'))
            kernels[dispatch_id(r)] = Dispatch(key, int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Queue_Id'])
    for r in rows(path('counter_collection.csv')):
        # Counter-only CSVs on some SDKs don't include timestamps. Join to kernel trace
        # IN THIS PASS, on dispatch, not host enqueue correlation (graphs are 1:N).
        d = kernels.get(dispatch_id(r))
        name = r['Counter_Name']
        if d is not None and name in events:
            if name in d.pmc:
                raise ValueError(f'duplicate SDK aggregate for {dispatch_id(r)}, {name}')
            d.pmc[name] = float(r['Counter_Value'])

    # SDK memory_copy_trace.csv lacks the byte count in several releases. Its JSON
    # record has `bytes` (NOT `size`, which is the C record struct size).
    sizes = {}
    jp = path('results.json')
    if jp.is_file():
        procs = json.loads(jp.read_bytes())['rocprofiler-sdk-tool']
        for proc in [procs] if isinstance(procs, dict) else procs:
            if int(proc['metadata']['pid']) != pid:
                continue
            for r in proc['buffer_records'].get('memory_copy', []):
                sizes[(str(r['correlation_id']['internal']), int(r['start_timestamp']), int(r['end_timestamp']))] = r.get('bytes')
            # CSV LDS_Block_Size may account for only STATIC LDS (zero for
            # some Triton kernels even though the launch requests 32 KiB).
            by_time = {(ds.start, key[-1]): ds for key, ds in kernels.items()}
            for r in proc['buffer_records'].get('kernel_dispatch', []):
                info = r['dispatch_info']
                ds = by_time.get((int(r['start_timestamp']), str(info['dispatch_id'])))
                if ds is not None:
                    ds.dispatch_lds = _int(info, 'group_segment_size')
    copies, by_corr = [], defaultdict(list)
    for r in rows(path('memory_copy_trace.csv')):
        if inside(r):
            n = _int(r, 'Bytes', 'Copy_Size', 'Size_Bytes')
            corr = r['Correlation_Id']
            if n is None:
                n = sizes.get((corr, int(r['Start_Timestamp']), int(r['End_Timestamp'])))
            copies.append(('transfer/' + r['Direction'], n))
            by_corr[corr].append(n)
    for r in rows(path('hip_api_trace.csv')):
        if inside(r) and re.search(r'memcpy|memset', r['Function'], re.I):
            bs = by_corr[r['Correlation_Id']]
            n = _int(r, 'Bytes', 'Size_Bytes')
            if n is None:
                n = _hip_size(r['Function'], r.get('Arguments', ''))
            if n is None and bs and None not in bs:
                n = sum(bs)
            copies.append(('api/' + r['Function'], n))
    agents = [r for r in rows(path('agent_info.csv')) if r.get('Name') == 'gfx1102']
    return Trace(list(kernels.values()), copies, agents[0] if len(agents) == 1 else {})


def hip_argument_payload(line):
    """CLR HIP LOG_API entry (positional API arguments). Returns are not operations.

    This is request payload on the separate tensor replay, not bytes at a cache
    interface. In particular memsetD32 takes an element count, not a byte size.
    Only decode documented signatures; don't interpret an opaque descriptor as a size.
    """
    m = re.search(r'\b(hip(?:Drv)?(?:Memcpy|Memset)\w*)\s*\(\s*([^)]*)\)', line.replace('(nil)', '0x0'))
    if not m:
        return None
    name = m[1].removesuffix('_spt')
    args = re.split(r'[,\s]+', m[2].strip(' ,'))
    op = name.removesuffix('Async')
    direction = {'hipMemcpyHostToDevice': 'H2D', 'hipMemcpyDeviceToHost': 'D2H', 'hipMemcpyDeviceToDevice': 'D2D',
                 'hipMemcpyHostToHost': 'H2H', 'hipMemcpyDefault': 'default'}
    label = next((v for k, v in direction.items() if k in args), '')
    n = None
    try:
        if op in ('hipMemcpy', 'hipMemcpyWithStream', 'hipMemcpyDtoD', 'hipMemcpyHtoD', 'hipMemcpyDtoH', 'hipMemset'):
            n = int(args[2], 0)
        elif op in ('hipMemsetD8', 'hipMemsetD16', 'hipMemsetD32'):
            n = int(args[2], 0) * (int(op.split('D')[-1]) // 8)
        elif op == 'hipMemset2D':
            n = int(args[3], 0) * int(args[4], 0)  # width * height, not pitch
        elif op == 'hipMemcpy2D':
            n = int(args[4], 0) * int(args[5], 0)
        elif op == 'hipMemcpyPeer':
            n = int(args[4], 0)
    except (ValueError, IndexError):
        pass
    return 'HIP arguments/' + m[1] + (' ' + label if label else ''), n


def _hip_size(name, args):
    def arg(key):
        m = re.search(r'\b(?:' + key + r')\s*(?:\(|=)\s*(0x[0-9a-fA-F]+|\d+)', args)
        return int(m[1], 0) if m else None
    if '3D' in name or '2D' in name:
        w, h = arg('width|WidthInBytes'), arg('height|Height')
        return w*h if w is not None and h is not None and '2D' in name else None
    n = arg('sizeBytes|size_bytes|size|ByteCount|count')
    if n is None:
        return None
    m = re.search(r'MemsetD(8|16|32)', name)
    return n * (int(m[1])//8 if m else 1)


def read_v1(folder, pid, events=()):
    # --hsa-trace keeps the v1 per-dispatch `results.txt` counter path active
    # alongside roctracer. Never use *.stats.csv (includes the warmup).
    with closing(sqlite3.connect((folder/'r.db').as_uri() + '?mode=ro', uri=True)) as db:
        db.row_factory = sqlite3.Row
        lo, hi = bounds(list(db.execute('SELECT Name, BeginNs FROM rocTX WHERE pid=?', (pid,))))
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}

        def records(table):
            if table in tables:
                yield from map(dict, db.execute(f'SELECT * FROM "{table}" WHERE pid=? AND BeginNs>=? AND EndNs<=?', (pid, lo, hi)))

        copies = []
        api_sizes = {}
        for r in records('HIP'):
            name = r['Name']
            if re.search(r'memcpy|memset', name, re.I):
                n = _hip_size(name, str(r.get('args', '')))
                api_sizes[r['Index']] = n
                copies.append(('api/' + name, n))
        transfers = list(records('COPY'))
        multiplicity = Counter(r['Index'] for r in transfers)
        for r in transfers:
            # Don't multiply one HIP request's payload across several DMA chunks,
            # or guess that an unrelated HSA async-copy ID is a HIP correlation.
            n = api_sizes.get(r['Index']) if multiplicity[r['Index']] == 1 and r['Name'] != 'async-copy' else None
            copies.append(('transfer/' + r['Name'], n))
        kernels = []
        for r in rows(folder/'r.csv'):
            if int(r['pid']) != pid or not lo <= int(r['BeginNs']) <= int(r['EndNs']) <= hi:
                continue
            k = Kernel(r['KernelName'].strip('"'), r['grd'], r['wgr'], _int(r, 'arch_vgpr', 'vgpr'),
                       _int(r, 'sgpr'), _int(r, 'lds'), _int(r, 'scr'))
            values = {}
            for e in events:
                if r.get(e):
                    values[e] = float(r[e])
                else:  # raw multi-instance counters, e.g. GL2C_HIT[0], ...
                    parts = [float(v) for key, v in r.items() if re.fullmatch(re.escape(e) + r'\[\d+\]', key) and v]
                    if parts:
                        values[e] = sum(parts)
            kernels.append(Dispatch(k, int(r['BeginNs']), int(r['EndNs']), r['queue-id'], values, k.lds, _int(r, 'wave_size')))
        if not kernels and not events:  # tracer-only install: don't invent register counts or grid
            for r in records('OPS'):
                if r['Name'] != '<barrier packet>':
                    kernels.append(Dispatch(Kernel(r['Name'], '?', '?', None, None, None, None),
                                            r['BeginNs'], r['EndNs'], str(r['queue-id'])))
        return Trace(kernels, copies)


# Prefer counts for pooled ratios. Each tuple is a separate, legal-to-attempt
# recipe; never request CDNA event names unconditionally on RDNA. Sizes in the
# SDK's FETCH_SIZE/WRITE_SIZE expressions are KiB (the formulas divide by 1024).
METRICS = {
    'L2_hit_%': [('GL2C_HIT_sum', 'GL2C_MISS_sum'), ('GL2C_HIT', 'GL2C_MISS'),
                 ('TCC_HIT_sum', 'TCC_MISS_sum'), ('TCC_HIT', 'TCC_MISS'), ('L2CacheHit',), ('L2CacheHitRate',)],
    'L1_TCP_hit_%': [('TCP_HIT', 'TCP_MISS'), ('TCP_CACHE_HIT', 'TCP_CACHE_MISS'), ('TCPHitRate',), ('TCP_CACHE_HIT_RATE',)],
    'LDS_conflict_%': [('LDSBankConflict',), ('SQC_LDS_BANK_CONFLICT', 'SQC_LDS_IDX_ACTIVE')],
    'MemUnitBusy_%': [('MemUnitBusy',)], 'VALUBusy_%': [('VALUBusy',)],
    'occupancy_%': [('OccupancyPercent',), ('SQ_WAVE_CYCLES', 'GRBM_GUI_ACTIVE')],
    'fetch_B': [('FETCH_SIZE',), ('FetchSize',), tuple(f'GL2C_EA_RDREQ_{n}B' for n in (32, 64, 96, 128))],
    'write_B': [('WRITE_SIZE',), ('WriteSize',), ('GL2C_MC_WRREQ_sum', 'GL2C_EA_WRREQ_64B_sum'),
                ('GL2C_MC_WRREQ', 'GL2C_EA_WRREQ_64B')],
}


def counter_plan(listing):
    # --list-avail (SDK) and --list-basic/--list-derived (v1). Match names,
    # not substrings (VALUBusy vs VALUBusyCycles), descriptions or expressions.
    # New SDKs list every visible GPU, each with a GPU:/Name: heading.
    sections = re.split(r'(?m)(?=^GPU\s*:\s*\d+\s*$)', listing)
    named = [s for s in sections if re.search(r'(?im)^Name\s*:\s*gfx\w+', s)]
    if named:
        listing = '\n'.join(s for s in named if re.search(r'(?im)^Name\s*:\s*gfx1102\b', s))
    if len(set(re.findall(r'gpu-agent(\d+)\s*:', listing))) > 1:
        raise ValueError('legacy catalog covers multiple devices; expose just the profiled adapter')
    names = set()
    for line in listing.splitlines():
        m = re.match(r'^\s*(?:Counter[ _]Name|(?:Basic|Derived) Counter|Name)\s*:\s*(\w+)', line, re.I)
        if m:
            names.add(m[1])
        else:
            m = re.match(r'^\s*(?:gpu-agent\d+\s*:\s*)?(\w+)(?:\[\d+(?:[:-]\d+)?\])?\s*:\s', line)
            if m:
                names.add(m[1])
            elif re.fullmatch(r'\s*\w+(?:\s+\w+)*\s*', line):
                names.update(line.split())
    plan = {m: next((es for es in options if names.issuperset(es)), ()) for m, options in METRICS.items()}
    if not any(plan.values()) and not ({'GRBM_COUNT', 'SQ_WAVES'} & names) and 'no pmc counters' not in listing.lower():
        raise ValueError('no recognizable target counter catalog; inspect list-*.log')
    return plan


def metric_value(metric, events, totals, n, cus):
    """B = sum across calls. Rates from counts pooled; SDK % metrics = mean per call."""
    def pct(a, b):
        return 100*a/b if b else None
    if metric in ('fetch_B', 'write_B'):
        if len(events) == 1:
            return 1024 * totals[0]
        if metric == 'fetch_B':
            return sum(x*y for x, y in zip(totals, (32, 64, 96, 128), strict=True))
        # All GL2C MC writes are 32 or 64 B; 64B requests are a subset.
        return 32 * sum(totals) if totals[0] >= totals[1] else None
    if len(events) == 1:
        return totals[0]/n
    a, b = totals
    if 'hit' in metric:
        return pct(a, a+b)
    if metric == 'occupancy_%':  # gfx11 v1 metrics.xml: 32 wave slots per CU
        return pct(a, b*cus*32) if cus else None
    return pct(a, b)


def grouped(trace):
    groups = defaultdict(list)
    for d in trace.kernels:
        groups[d.kernel].append(d)
    return groups


def collect_metric(metric, events, pmc, reference, cus):
    """No cross-process ID joins. Require same launch multiplicity per signature."""
    groups = grouped(pmc)
    result = {}
    for key, timed in reference.items():
        ds = groups[key]
        if len(ds) == len(timed) and all(all(math.isfinite(d.pmc.get(e, math.nan)) for e in events) for d in ds):
            sums = [sum(d.pmc[e] for d in ds) for e in events]
            result[key] = metric_value(metric, events, sums, len(ds), cus)
    return result


def copy_rows(pairs, updates):
    agg = defaultdict(list)
    for name, n in pairs:
        agg[name].append(n)
    return [dict(op=name, calls=len(bs), B_per_update=sum(bs)/updates if None not in bs else None,
                 known_B_per_update=sum(n for n in bs if n is not None)/updates,
                 unknown_sizes=bs.count(None)) for name, bs in sorted(agg.items())]


def wave32_grid_ceiling(k):
    """Grid supply alone, assuming wave32 and 32 CU × 2 SIMD × 16 slots (7600 XT).

    This is NOT measured occupancy. Ignore VGPR/LDS limits, tail waves and stalls.
    v1 flat grid/workgroup products don't identify the per-axis tail groups.
    """
    if len(k.grid.split('x')) != 3 or len(k.wg.split('x')) != 3:
        return None
    grid, wg = ([int(x) for x in s.split('x')] for s in (k.grid, k.wg))
    if min(*grid, *wg) <= 0:
        return None
    groups = math.prod((g + w - 1)//w for g, w in zip(grid, wg, strict=True))
    return min(100., 100 * groups * ((math.prod(wg) + 31)//32) / 1024)


def summarize(trace, meta, measured):
    groups = grouped(trace)
    if not groups:
        raise ValueError('empty marked GPU kernel window (not zero utilization)')
    updates, ns = len(meta['draws']), meta['wall_ns']
    kernels = []
    for k, calls in groups.items():
        values = {m: measured.get(m, {}).get(k) for m in METRICS}
        kernels.append(dict(**asdict(k), calls=len(calls), ms=sum(d.end-d.start for d in calls)*1e-6,
                            dispatch_lds_B=sorted({d.dispatch_lds for d in calls if d.dispatch_lds is not None}),
                            wave_sizes=sorted({d.wave for d in calls if d.wave is not None}),
                            wave32_grid_ceiling_pct=wave32_grid_ceiling(k) if '7600 XT' in meta.get('device','').upper() else None,
                            **values))
    kernels.sort(key=lambda r: -r['ms'])
    def complete_sum(metric):
        xs = [r[metric] for r in kernels]
        return sum(xs) if None not in xs else None
    read, write = map(complete_sum, ('fetch_B', 'write_B'))
    gbs = None if read is None or write is None else (read + write) / ns
    end = busy = 0
    for d in sorted(trace.kernels, key=lambda x: x.start):
        busy += max(0, d.end - max(d.start, end))
        end = max(end, d.end)
    return dict(kernels=kernels, kernel_active_fraction=busy/ns, agent=trace.agent, copies=copy_rows(trace.copies, updates),
                fetch_GB_s=None if read is None else read/ns,
                write_GB_s=None if write is None else write/ns, kernel_traffic_GB_s=gbs,
                fraction_of_288=None if gbs is None else gbs/PEAK, infinity_cache_MiB=32)
