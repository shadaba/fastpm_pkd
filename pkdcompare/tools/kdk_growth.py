#!/usr/bin/env python3
"""Linear-growth error of pkdgrav3's KDK leapfrog (cosmic-time steps, exact kick/drift integrals) for a step schedule.
Units H0 = 1. Displacement Psi of the growing mode: d/dt(a^2 dPsi/dt) = 1.5 Om Psi / a. pkdgrav3 momentum p = a^2 dx/dt,
kick dp = 1.5 Om Psi * int dt/a, drift dx = p * int dt/a^2. Steps uniform in t inside each output interval (nSteps[j])."""
import numpy as np
from scipy.integrate import quad, solve_ivp

Om, OL = 0.3137721, 0.6862279
E = lambda a: np.sqrt(Om / a**3 + OL)
def t_of_a(a): return quad(lambda x: 1.0 / (x * E(x)), 1e-8, a, epsabs=0, epsrel=1e-12)[0]
# accurate a(t) for flat matter+Lambda
def a_of_t(t): return (Om / OL) ** (1 / 3) * np.sinh(1.5 * np.sqrt(OL) * t) ** (2 / 3)

# exact growing mode by ODE in t (high accuracy), started deep in matter domination
def growth_exact(ts):
    t0 = t_of_a(1e-4)
    a0 = a_of_t(t0)
    # matter-dominated growing mode: Psi = a, dPsi/dt = da/dt
    y0 = [a0, a0**2 * (a0 * E(a0))]          # Psi, p = a^2 dPsi/dt with dPsi/dt = a H
    f = lambda t, y: [y[1] / a_of_t(t) ** 2, 1.5 * Om * y[0] / a_of_t(t)]
    sol = solve_ivp(f, (t0, ts[-1]), y0, t_eval=ts, rtol=1e-12, atol=1e-14, method='DOP853')
    return sol.y[0], sol.y[1]

zout = [11.98045497, 10.61915522, 9.480391177, 8.562201329, 7.791370328, 7.113615379, 6.545544051, 6.071067812, 5.62642742, 5.257375098, 4.908876781, 4.60114516, 4.329762698, 4.071529054, 3.844278612, 3.644922356, 3.453770193, 3.270484501, 3.110414757, 2.956344876, 2.822625817, 2.69342628, 2.568593511, 2.461177552, 2.344194473, 2.255948088, 2.157942869, 2.062887643, 1.982064364, 1.903373845, 1.826759806, 1.752167453, 1.689799771, 1.618821511, 1.55947562, 1.501474585, 1.444787928, 1.389385864, 1.335239283, 1.291055636, 1.239137345, 1.196771984, 1.155208193, 1.106368382, 1.066515062, 1.027415783, 0.9966696725, 0.9588918958, 0.9218288894, 0.8926840225, 0.8568736952, 0.8287138849, 0.7941138979, 0.7669058508, 0.7401104185, 0.7137213435, 0.6812970606, 0.6557999004, 0.630689409, 0.6059597225, 0.5876588836, 0.5635817625, 0.539869775, 0.516517384, 0.4992357922, 0.4764996225, 0.4596740563, 0.4375378471, 0.4211562728, 0.3996041925, 0.3836548941, 0.3678873471, 0.3471430993, 0.3317916254, 0.3166150903, 0.3016115007, 0.2867788856, 0.2672646616, 0.2528234486, 0.2385468015, 0.2244328451, 0.2104797254, 0.2012660933, 0.1875769722, 0.1740438464, 0.1606649384, 0.1474384909, 0.1343627663, 0.1257285026, 0.1129001759, 0.1002180354, 0.09184366617, 0.07940147675, 0.06710107327, 0.0589787756, 0.0469111006, 0.03894248, 0.02710313017, 0.01928527901, 0.007669934337, 0]
nprod = [124, 20, 20, 20, 20, 21, 20, 19, 21, 19, 20, 20, 20, 21, 20, 19, 20, 21, 20, 21, 19, 20, 21, 19, 22, 18, 21, 21, 19, 20, 20, 21, 18, 22, 19, 20, 20, 21, 21, 18, 22, 19, 19, 23, 20, 20, 16, 21, 21, 17, 22, 18, 23, 19, 19, 19, 24, 20, 20, 20, 16, 21, 21, 22, 16, 22, 17, 23, 17, 23, 18, 18, 24, 19, 19, 19, 19, 26, 20, 20, 20, 20, 14, 21, 21, 21, 22, 22, 15, 22, 22, 15, 23, 23, 16, 24, 16, 24, 16, 25, 16]
assert len(zout) == 101 and len(nprod) == 101

ai = 1 / 50.0
tb = [t_of_a(ai)] + [t_of_a(1 / (1 + z)) for z in zout]
Dex, Pex = growth_exact(np.array(tb))
Dex, Pex = np.asarray(Dex), np.asarray(Pex)

def kdk(nsteps):
    psi, p = Dex[0], Pex[0]       # start exactly on the growing mode at z = 49
    out = []
    for j in range(101):
        ts = np.linspace(tb[j], tb[j + 1], nsteps[j] + 1)
        for n in range(nsteps[j]):
            t0, t1 = ts[n], ts[n + 1]; th = 0.5 * (t0 + t1)
            p += 1.5 * Om * psi * quad(lambda t: 1 / a_of_t(t), t0, th, epsrel=1e-12)[0]
            psi += p * quad(lambda t: 1 / a_of_t(t) ** 2, t0, t1, epsrel=1e-12)[0]
            p += 1.5 * Om * psi * quad(lambda t: 1 / a_of_t(t), th, t1, epsrel=1e-12)[0]
        out.append((psi / Dex[j + 1] - 1, p / Pex[j + 1] - 1))
    return np.array(out)

def report(name, ns):
    e = kdk(ns)
    idx = {'z=11.98': 0, 'z=4.91': 10, 'z=2.00': 28, 'z=0.79': 52, 'z=0': 100}
    s = '  '.join(f"{k}: D {100*e[i,0]:+.3f}% v {100*e[i,1]:+.3f}%" for k, i in idx.items())
    print(f"{name:28s} steps {sum(ns):5d}  {s}")

report('production (2126)', nprod)
for n0 in (5, 10, 24, 50):
    report(f'1 per output, {n0} to z=12', [n0] + [1] * 100)
report('2 per output, 24 to z=12', [24] + [2] * 100)
