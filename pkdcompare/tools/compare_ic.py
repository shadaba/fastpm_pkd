"""Compare pkdgrav3 ICs (tipsy standard, double pos/vel, written with nSteps = 0)
with FastPM ICs made with pkdgrav3_seed, particle by particle.

pkdgrav3: positions in box units [-0.5, 0.5), particle i of the file has
  order = ix + N (iy + N iz) and Lagrangian position (i + 0.5)/N - 0.5.
FastPM: positions in Mpc/h [0, L), ID = iz + N (iy + N ix) (C order), lattice i L/N.

usage: python compare_ic.py <pkd tipsy file> <fastpm snapshot dir (…/fastpm_0.0200)> N L
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bigfile_np import read_block


def read_tipsy_std(fn, dpos, dvel):
    with open(fn, 'rb') as f:
        hdr = np.frombuffer(f.read(32), dtype=np.dtype([('time', '>f8'), ('n', '>i4'), ('ndim', '>i4'),
                            ('nsph', '>i4'), ('ndark', '>i4'), ('nstar', '>i4'), ('pad', '>i4')]))[0]
        fp, fv = ('>f8' if dpos else '>f4'), ('>f8' if dvel else '>f4')
        dt = np.dtype([('mass', '>f4'), ('pos', fp, 3), ('vel', fv, 3), ('eps', '>f4'), ('phi', '>f4')])
        assert hdr['nsph'] == 0 and hdr['nstar'] == 0
        d = np.frombuffer(f.read(dt.itemsize * hdr['ndark']), dtype=dt)
    return hdr, d


def main():
    tipsy, fdir, N, L = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
    sz = os.path.getsize(tipsy); dp = (sz - 32) // N**3 > 36
    hdr, d = read_tipsy_std(tipsy, dp, dp)
    print('pkdgrav3: a = %.6f, n = %d' % (hdr['time'], hdr['ndark']))
    idx = np.arange(N ** 3)
    ix, iy, iz = idx % N, (idx // N) % N, idx // N ** 2
    q_pkd = (np.stack([ix, iy, iz], 1) + 0.5) / N - 0.5
    dx_pkd = d['pos'] - q_pkd
    dx_pkd -= np.round(dx_pkd)            # periodic wrap, box units
    dx_pkd *= L                           # Mpc/h
    v_pkd = d['vel'].astype('f8')

    x = read_block(os.path.join(fdir, '1/Position')).astype('f8')
    v = read_block(os.path.join(fdir, '1/Velocity')).astype('f8')
    fid = read_block(os.path.join(fdir, '1/ID')).astype('i8')
    fx, fy, fz = fid // N ** 2, (fid // N) % N, fid % N
    order = fx + N * (fy + N * fz)        # pkdgrav3 order of the same lattice site
    srt = np.argsort(order)
    assert np.array_equal(order[srt], idx)
    q_f = np.stack([fx, fy, fz], 1)[srt] * (L / N)
    dx_f = x[srt] - q_f
    dx_f -= L * np.round(dx_f / L)
    v_f = v[srt]

    rms_p = np.sqrt(np.mean(dx_pkd ** 2, 0))
    rms_f = np.sqrt(np.mean(dx_f ** 2, 0))
    print('rms displacement per axis [Mpc/h]  pkdgrav3', rms_p, ' FastPM', rms_f)
    diff = dx_f - dx_pkd
    print('displacement difference: rms %.3e  max %.3e Mpc/h  (rms / rms disp = %.3e)'
          % (np.sqrt(np.mean(diff ** 2)), np.abs(diff).max(), np.sqrt(np.mean(diff ** 2)) / np.sqrt(np.mean(dx_pkd ** 2))))
    for a in range(3):
        c = np.corrcoef(dx_f[:, a], dx_pkd[:, a])[0, 1]
        s = np.dot(dx_f[:, a], dx_pkd[:, a]) / np.dot(dx_pkd[:, a], dx_pkd[:, a])
        cv = np.corrcoef(v_f[:, a], v_pkd[:, a])[0, 1]
        sv = np.dot(v_f[:, a], v_pkd[:, a]) / np.dot(v_pkd[:, a], v_pkd[:, a])
        print('axis %d: corr(dx) = %.8f slope = %.6f | corr(v) = %.8f  v_fastpm / v_pkd = %.6e' % (a, c, s, cv, sv))
    # velocity residual after removing the unit conversion
    sv = np.dot(v_f.ravel(), v_pkd.ravel()) / np.dot(v_pkd.ravel(), v_pkd.ravel())
    dv = v_f - sv * v_pkd
    print('velocity: unit factor %.6e, residual rms / rms = %.3e' % (sv, np.sqrt(np.mean(dv ** 2) / np.mean(v_f ** 2))))


if __name__ == '__main__':
    main()
