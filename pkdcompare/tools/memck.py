"""halo_otf memory checkpoints of FastPM logs: peak (summed VmHWM since the last checkpoint) per output and stage."""
import re, sys
ck = re.compile(r'halo_otf memory snap (\d+) (\S+)\s*: peak ([\d.]+) GB .*now ([\d.]+) GB, largest rank peak ([\d.]+) GB')
for f in sys.argv[1:]:
    rows, order = {}, []
    for line in open(f, errors='replace'):
        m = ck.search(line)
        if not m: continue
        s, st = int(m.group(1)), m.group(2)
        if st not in order: order.append(st)
        rows.setdefault(s, {})[st] = (float(m.group(3)), float(m.group(4)), float(m.group(5)))
    print('#', f, '(peak GB, summed VmHWM since the previous checkpoint)')
    print('snap ' + ' '.join('%9s' % st for st in order))
    for s in sorted(rows):
        print('%4d ' % s + ' '.join('%9.2f' % rows[s][st][0] if st in rows[s] else '%9s' % '-' for st in order))
