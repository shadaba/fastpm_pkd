#!/usr/bin/env python3
"""One row per output from the halo_otf lines of a FastPM run.log (the format of results/prod2048/outputs.tsv).

Usage: otf_times_tsv.py RUN_LOG OUT_TSV [header text]

Columns: snap z halos, the stage times of the 'halo_otf snap N (z = ...): ... total ... s' line (s), then
before_now (VmRSS summed over ranks at the start of the output) and the stage peaks fof/split/SO/fields
(VmHWM summed over ranks) of the 'halo_otf memory snap N <stage>' lines, in GB as the log prints them.
"""
import re
import sys

TIMES = ['fof+ids', 'links', 'centre', 'SO', 'spheres', 'fields', 'write', 'total']
PEAKS = ['fof', 'split', 'SO', 'fields']

tline = re.compile(r'halo_otf snap (\d+) \(z = ([-0-9.eE+]+)\): (\d+) halos; time (.*?) s \[')
mline = re.compile(r'halo_otf memory snap (\d+) (\w+)\s*: peak ([0-9.]+) GB .*?now ([0-9.]+) GB')

rows = {}
for line in open(sys.argv[1], errors='replace'):
    m = tline.search(line)
    if m:
        r = rows.setdefault(int(m.group(1)), {})
        r['z'], r['halos'] = float(m.group(2)), int(m.group(3))
        w = m.group(4).split()
        r.update({w[i]: float(w[i + 1]) for i in range(0, len(w) - 1, 2)})
        continue
    m = mline.search(line)
    if m:
        r = rows.setdefault(int(m.group(1)), {})
        stage, peak, now = m.group(2), float(m.group(3)), float(m.group(4))
        if stage == 'before':
            r['before_now'] = now
        if stage in PEAKS:
            r[stage + '_peak'] = peak

cols = ['fof_ids' if t == 'fof+ids' else t for t in TIMES] + ['before_now'] + [p + '_peak' for p in PEAKS]
keys = TIMES + ['before_now'] + [p + '_peak' for p in PEAKS]
with open(sys.argv[2], 'w') as f:
    if len(sys.argv) > 3:
        f.write('# ' + sys.argv[3] + '\n')
    f.write('# snap z halos ' + ' '.join(cols) + '\n')
    for s in sorted(rows):
        r = rows[s]
        if 'total' not in r:
            continue
        f.write(f"{s} {r['z']:.4f} {r['halos']} " + ' '.join(f"{r.get(k, float('nan')):.3f}" for k in keys) + '\n')
print(f'{len(rows)} outputs -> {sys.argv[2]}')
