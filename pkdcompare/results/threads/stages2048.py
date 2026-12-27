"""PSS (mem.tsv) and MemAvailable (meminfo.tsv) per stage of the 2048^3 v23 run: stages from run.log's halo_otf
memory checkpoints (each checkpoint closes the stage since the previous one) and the force steps (FORCE .. KICK)."""
import re, sys, datetime as dt
import numpy as np
D = sys.argv[1]
OFF = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0    # run.log t = mem.tsv t - OFF (FastPM starts after the monitor)
ts = re.compile(r'^\[ (\d+\.\d+) \]: (.*)')
ck = re.compile(r'halo_otf memory snap (\d+) (\S+)\s*: peak ([\d.]+) GB')
ev = []          # (t, kind, snap, stage, vmhwm_peak)
force = []       # (t0, t1)
f0 = None
for line in open(f'{D}/run.log', errors='replace'):
    m = ts.match(line)
    if not m: continue
    t, msg = float(m.group(1)), m.group(2)
    c = ck.search(msg)
    if c: ev.append((t, int(c.group(1)), c.group(2), float(c.group(3)))); continue
    if 'Action = FORCE' in msg: f0 = t
    elif 'Action = KICK' in msg and f0 is not None: force.append((f0, t)); f0 = None
mem = np.loadtxt(f'{D}/mem.tsv', comments='#')
tm, pss = mem[:, 0] - OFF, mem[:, 2] * 1024 / 1e9          # GB (decimal), as the checkpoints
hdr = open(f'{D}/mem.tsv').readline()
t0 = dt.datetime.fromisoformat(re.search(r'started (\S+)\)', hdr).group(1)).timestamp()
mi = np.loadtxt(f'{D}/meminfo.tsv', comments='#')
ti, avail = mi[:, 0] - t0 - OFF, mi[:, 1] * 1024 / 2**30   # GiB
stages = {}
prev = 0.0
for t, snap, st, peak in ev:
    stages.setdefault(st, []).append((prev, t, snap, peak)); prev = t
stages['force'] = [(a, b, -1, np.nan) for a, b in force]
print(f'# mem.tsv {len(tm)} samples (PSS summed over the run\'s processes), meminfo.tsv {len(ti)} samples to t = '
      f'{ti[-1]:.0f} s; run.log t = monitor t - {OFF} s')
print(f'{"stage":8s} {"n":>4s} {"PSS max GB":>10s} {"at snap":>8s} {"PSS mean of max":>15s} {"VmHWM sum max":>13s} '
      f'{"MemAvail min GiB":>16s}')
for st in ['force', 'before', 'fof', 'split', 'links', 'centre', 'SO', 'spheres', 'fields', 'write']:
    rows = stages[st]
    mx, at, av = [], [], []
    for a, b, snap, peak in rows:
        s = (tm > a) & (tm <= b)
        if s.any(): mx.append(pss[s].max()); at.append(snap)
        s = (ti > a) & (ti <= b)
        if s.any(): av.append(avail[s].min())
    mx = np.array(mx)
    vm = max(r[3] for r in rows)
    j = int(np.argmax(mx)) if len(mx) else -1
    print(f'{st:8s} {len(rows):4d} {mx.max() if len(mx) else np.nan:10.1f} {at[j] if j >= 0 else -1:8d} '
          f'{mx.mean() if len(mx) else np.nan:15.1f} {vm:13.1f} {min(av) if av else np.nan:16.1f}')
