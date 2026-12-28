import json, sys
d = json.load(open(sys.argv[1]))
names = ['la2', 'la4', 'la6', 'la8', 'ld2', 'ld4', 'ld6', 'ld8'] + (['lm200b'] if len(sys.argv) > 2 else [])
print('largest |median| / largest rms [dex] over the 10 outputs and mass bins with >= 200 halos; (all): all halos')
print('%-9s' % 'var' + ''.join('%17s' % n for n in names))
for var, outs in d.items():
    short = var.replace('v24h_', '').replace('_s63048', '')
    row, rowall = [], []
    for n in names:
        mm = mr = am = ar = 0
        for s, o in outs.items():
            e = o['env'].get(n)
            if not e: continue
            for cnt, med, rms in e['bins']:
                if cnt >= 200 and med is not None:
                    mm = max(mm, abs(med)); mr = max(mr, rms)
            cnt, med, rms = e['all']
            if med is not None:
                am = max(am, abs(med)); ar = max(ar, rms)
        row.append('%7.4f/%7.4f  ' % (mm, mr)); rowall.append('%7.4f/%7.4f  ' % (am, ar))
    print('%-9s' % short + ''.join(row))
    print('%-9s' % ' (all)' + ''.join(rowall))
print('\nfixed-scale columns: largest rms(diff)/rms over the outputs')
for var, outs in d.items():
    short = var.replace('v24h_', '').replace('_s63048', '')
    mx = {}
    for s, o in outs.items():
        for k, v in o.get('fixed', {}).items():
            if v is not None: mx[k] = max(mx.get(k, 0), v)
    print('%-9s' % short + '  '.join('%s %.2g' % (k, v) for k, v in sorted(mx.items())))
