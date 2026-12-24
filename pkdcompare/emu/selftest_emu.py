#!/usr/bin/env python3
"""Checks of emu_lib (notes sec:emu): cube symmetries keep a gradient field a gradient, CIC painting conserves mass and
has a gradient, model sizes and the zero start, and the Eulerian loss is zero for the exact correction.

    selftest_emu.py [--synth PREFIX]    (also writes a synthetic (15, 64^3) float16 set PREFIX.npy/.json for --bench)
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emu_lib as E  # noqa: E402


def grad(p):
    return np.stack([(np.roll(p, -1, a) - np.roll(p, 1, a)) / 2 for a in range(3)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--synth', default='')
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    n = 12
    phi = rng.normal(size=(n, n, n))
    x = np.zeros((15, n, n, n), np.float32)
    for t in E.VEC:
        x[list(t)] = grad(phi)
    worst = 0.0
    for p, f in E.SYMMETRIES:
        y = E.symmetry(x, p, f)
        phi2 = phi.transpose(p)
        for d in range(3):
            if f[d]:
                phi2 = np.flip(phi2, d)
        g2 = grad(phi2)
        for t in E.VEC:
            worst = max(worst, float(np.abs(y[list(t)] - g2).max()))
    print('symmetries: %d, worst gradient mismatch %.1e' % (len(E.SYMMETRIES), worst))
    assert worst < 1e-5

    pos = (torch.rand(2, 1000, 3, dtype=torch.float64) * 28 + 2).requires_grad_(True)
    c = E.cic_paint(pos, 32)
    (c ** 2).sum().backward()
    print('cic: mass %.6f (2000), |grad| %.3g' % (float(c.sum()), float(pos.grad.abs().sum())))
    assert abs(float(c.sum()) - 2000) < 1e-6 and float(pos.grad.abs().sum()) > 0
    # finite-difference check of one coordinate
    p0 = pos.detach().clone()
    e = 1e-6
    p1 = p0.clone()
    p1[0, 5, 1] += e
    num = (float((E.cic_paint(p1, 32) ** 2).sum()) - float((E.cic_paint(p0, 32) ** 2).sum())) / e
    print('cic: d/dx analytic %.6f numeric %.6f' % (float(pos.grad[0, 5, 1]), num))
    assert abs(num - float(pos.grad[0, 5, 1])) < 1e-3 * max(1.0, abs(num))

    for arch in ('XS', 'S', 'M'):
        net = E.make_model(arch)
        n_in, S = net.in_size(24)
        out = net(torch.randn(1, E.N_IN, n_in, n_in, n_in))
        print('arch %-2s: input %d -> output %d (margin %d), %.2fM parameters, zero start %s' % (
            arch, n_in, out.shape[-1], net.margin(), sum(p.numel() for p in net.parameters()) / 1e6,
            float(out.abs().max()) == 0))
        assert out.shape[-1] == S and float(out.abs().max()) == 0

    S = 16
    psi = torch.randn(2, 3, S, S, S) * 3
    tgt = torch.randn(2, 6, S, S, S)
    L = E.Loss(1.0, 1.0, 2, 8)
    l_lag, l_vel, l_eul = L.parts(tgt.clone(), psi, tgt)
    print('loss at the exact correction: %.2e %.2e %.2e' % (float(l_lag), float(l_vel), float(l_eul)))
    assert float(l_lag) == 0 and float(l_vel) == 0 and float(l_eul) < 1e-10

    if a.synth:
        N = 64
        arr = rng.normal(size=(15, N, N, N)).astype(np.float16)
        arr[0:3] *= 30
        np.save(a.synth + '.npy', arr)
        rms = {E_: 1.0 for E_ in ['psiF_x', 'psiF_y', 'psiF_z', 'vF_x', 'vF_y', 'vF_z', 'psiL_x', 'psiL_y', 'psiL_z',
                                  'dpsi_x', 'dpsi_y', 'dpsi_z', 'dv_x', 'dv_y', 'dv_z']}
        rms.update(psiF_x=30, psiF_y=30, psiF_z=30)
        json.dump(dict(z=0.0, rms=rms), open(a.synth + '.json', 'w'))
        print('synthetic set', a.synth)
    print('all checks passed')


if __name__ == '__main__':
    main()
