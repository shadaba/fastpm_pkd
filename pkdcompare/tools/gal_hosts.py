#!/usr/bin/env python3
"""Where the galaxies of each mock live: per mock and threshold, the satellite fraction, the galaxy-weighted mean
log10 host mass of centrals and of satellites, the fraction of satellites in hosts above 10^13 and 10^14, and the
occupation <N_cen>(M), <N_sat>(M) in 0.25-dex bins of the mock's own host mass column (the hosts are counted from the
halo table named in the mock's sidecar, hosts only, the same mass column).

  gal_hosts.py --mocks LABEL=PATH,... --thresholds=-18,-20 --out gal_hosts.json
"""
import argparse
import json

import numpy as np

EDGES = np.arange(10.75, 15.51, 0.25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mocks', required=True)
    ap.add_argument('--thresholds', default='-18,-19,-20,-21')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import pyarrow.parquet as pq
    ths = [float(t) for t in a.thresholds.split(',')]
    halo_counts = {}
    res = {'edges': EDGES.tolist(), 'thresholds': ths, 'mocks': {}}
    for item in a.mocks.split(','):
        lab, path = item.split('=')
        side = json.load(open(path + '.json'))
        hsrc, mcol = side['halos']['source'], side['halos']['mass_column']
        if (hsrc, mcol) not in halo_counts:
            t = pq.read_table(hsrc, columns=['pid', mcol])
            pid, m = t.column('pid').to_numpy(), t.column(mcol).to_numpy().astype(float)
            lm = np.log10(m[(pid == -1) & (m > 0)])
            halo_counts[(hsrc, mcol)] = np.histogram(lm, EDGES)[0]
        nh = halo_counts[(hsrc, mcol)]
        t = pq.read_table(path, columns=['abs_mag', 'is_central', 'halo_mass'])
        mag = t.column('abs_mag').to_numpy()
        cen = t.column('is_central').to_numpy().astype(bool)
        lm = np.log10(t.column('halo_mass').to_numpy().astype(float))
        R = {}
        for th in ths:
            s = mag < th
            c, sa = s & cen, s & ~cen
            nc = np.histogram(lm[c], EDGES)[0]
            ns = np.histogram(lm[sa], EDGES)[0]
            with np.errstate(invalid='ignore', divide='ignore'):
                R['%g' % th] = dict(N=int(s.sum()), fsat=float(sa.sum() / s.sum()),
                                    lm_cen=float(lm[c].mean()), lm_sat=float(lm[sa].mean()),
                                    sat13=float((lm[sa] > 13).mean()), sat14=float((lm[sa] > 14).mean()),
                                    Ncen=(nc / nh).tolist(), Nsat=(ns / nh).tolist())
        res['mocks'][lab] = dict(path=path, halos=hsrc, mass_column=mcol, nhalo=nh.tolist(), stats=R)
        print(lab, ' | '.join('%s: N %d fsat %.3f <lgM>c %.3f s %.3f sat>13 %.3f' % (
            k, v['N'], v['fsat'], v['lm_cen'], v['lm_sat'], v['sat13']) for k, v in R.items()), flush=True)
    with open(a.out, 'w') as f:
        json.dump(res, f)


if __name__ == '__main__':
    main()
