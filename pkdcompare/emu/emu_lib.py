"""Neural correction of FastPM particles (notes sec:emu): model, crops, augmentation, losses.

Data: the (15, N, N, N) arrays of prep_emu.py on the Lagrangian grid (lattice units for lengths, 100 km/s for
velocities). Inputs are channels 0-8 (psi_F, v_F, psi_L), the target channels 9-14 (d_psi = x_P - x_F, d_v).

Model: a 3D U-Net with valid (unpadded) 3^3 convolutions, as the field-level N-body emulators of He et al. (2019)
and Jamieson et al. (2023), so a tile of any size is corrected exactly as the crops it was trained on: the output
is the input shrunk by a fixed margin on each side, and tiles of the periodic grid are cut with that margin.
The last layer starts at zero: the untrained model returns FastPM unchanged.

Loss (sum of logs, so no weights are needed): Lagrangian MSE of d_psi and of d_v, each over its global variance,
and the Eulerian MSE of log(1 + n) for the CIC counts n of the crop's particles on a mesh of 1/res lattice cells,
painted from the corrected and from the pkdgrav3 positions (the same particles).
"""
import itertools

import numpy as np
import torch
import torch.nn as nn

VEC = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11), (12, 13, 14))   # vector triplets of the 15 channels
N_IN, N_OUT = 9, 6


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv3d(cin, cout, 3)
        self.c2 = nn.Conv3d(cout, cout, 3)
        self.act = nn.LeakyReLU(0.1)

    def forward(self, x):
        return self.act(self.c2(self.act(self.c1(x))))


def crop_to(x, n):
    """centre crop of the last three axes to n"""
    m = (x.shape[-1] - n) // 2
    return x[..., m:m + n, m:m + n, m:m + n] if m else x


class UNet(nn.Module):
    """chans[l] channels at level l (resolution 2^-l); two valid 3^3 convolutions per block"""

    def __init__(self, chans=(32, 64, 128, 256), cin=N_IN, cout=N_OUT):
        super().__init__()
        self.chans = tuple(chans)
        L = len(chans)
        self.enc = nn.ModuleList([Block(cin if l == 0 else chans[l], chans[l]) for l in range(L)])
        self.down = nn.ModuleList([nn.Conv3d(chans[l], chans[l + 1], 2, stride=2) for l in range(L - 1)])
        self.up = nn.ModuleList([nn.ConvTranspose3d(chans[l + 1], chans[l], 2, stride=2) for l in range(L - 1)])
        self.dec = nn.ModuleList([Block(2 * chans[l], chans[l]) for l in range(L - 1)])
        self.head = nn.Conv3d(chans[0], cout, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.act = nn.LeakyReLU(0.1)

    def forward(self, x):
        skips = []
        for l in range(len(self.chans)):
            x = self.enc[l](x)
            if l < len(self.chans) - 1:
                skips.append(x)
                x = self.act(self.down[l](x))
        for l in reversed(range(len(self.chans) - 1)):
            x = self.act(self.up[l](x))
            x = self.dec[l](torch.cat([crop_to(skips[l], x.shape[-1]), x], 1))
        return self.head(x)

    def out_size(self, n):
        """output size for input size n (None if the sizes do not work)"""
        L = len(self.chans)
        s = []
        for l in range(L):
            n -= 4
            if n <= 0:
                return None
            if l < L - 1:
                if n % 2:
                    return None
                s.append(n)
                n //= 2
        for l in reversed(range(L - 1)):
            n = 2 * n - 4
            if n <= 0 or n > s[l]:
                return None
        return n

    def in_size(self, out):
        """smallest input size giving at least out; returns (input, output)"""
        n = out
        while True:
            o = self.out_size(n)
            if o is not None and o >= out:
                return n, o
            n += 1

    def margin(self):
        n, o = self.in_size(16)
        return (n - o) // 2

    def flops_per_voxel(self):
        """multiply-adds x 2 per output voxel for a large tile (margins ignored)"""
        f = 0.0
        L = len(self.chans)
        for l in range(L):
            cin = N_IN if l == 0 else self.chans[l]
            f += 27 * (cin * self.chans[l] + self.chans[l] ** 2) / 8 ** l
            if l < L - 1:
                f += 8 * self.chans[l] * self.chans[l + 1] / 8 ** (l + 1)        # down (8 taps)
                f += self.chans[l + 1] * self.chans[l] / 8 ** l                  # up (one tap per output)
                f += 27 * (2 * self.chans[l] * self.chans[l] + self.chans[l] ** 2) / 8 ** l
        f += self.chans[0] * N_OUT
        return 2 * f


ARCH = {'M': (32, 64, 128, 256), 'S': (16, 32, 64), 'L': (64, 128, 256, 512), 'XS': (8, 16, 32)}


def make_model(arch):
    return UNet(ARCH[arch] if isinstance(arch, str) else arch)


# ---------------------------------------------------------------- crops and symmetries
def cut(arr, corner, n):
    """periodic crop arr[:, c0:c0+n, c1:c1+n, c2:c2+n] of a (C, N, N, N) array"""
    N = arr.shape[1]
    i = [(c + np.arange(n)) % N for c in corner]
    return arr[:, i[0]][:, :, i[1]][:, :, :, i[2]]


def symmetry(x, perm, flip):
    """apply an axis permutation and reflections to a (C, n, n, n) crop with the vector triplets VEC"""
    x = x.transpose((0,) + tuple(1 + p for p in perm))
    for d in range(3):
        if flip[d]:
            x = np.flip(x, 1 + d)
    x = x.copy()
    C = x.shape[0]
    for t in VEC:
        if t[2] >= C:
            continue
        comp = x[list(t)][list(perm)]
        for d in range(3):
            if flip[d]:
                comp[d] = -comp[d]
        x[list(t)] = comp
    return x


SYMMETRIES = [(p, f) for p in itertools.permutations(range(3)) for f in itertools.product((0, 1), repeat=3)]


# ---------------------------------------------------------------- losses
def cic_paint(pos, n):
    """CIC counts of points pos (B, P, 3) in mesh units on an n^3 mesh (no wrap; outside points dropped)"""
    B, P, _ = pos.shape
    i0 = torch.floor(pos)
    f = pos - i0
    i0 = i0.long()
    out = pos.new_zeros(B, n ** 3)
    for dx, dy, dz in itertools.product((0, 1), repeat=3):
        w = (f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1]) * \
            (f[..., 2] if dz else 1 - f[..., 2])
        ix, iy, iz = i0[..., 0] + dx, i0[..., 1] + dy, i0[..., 2] + dz
        ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n) & (iz >= 0) & (iz < n)
        idx = (ix.clamp(0, n - 1) * n + iy.clamp(0, n - 1)) * n + iz.clamp(0, n - 1)
        out.scatter_add_(1, idx, w * ok)
    return out.view(B, n, n, n)


def eulerian_counts(psi, dpsi, res=2, pad=24):
    """CIC counts on the mesh of the crop: psi (B, 3, S, S, S) FastPM displacement, dpsi the correction (lattice
    units). Positions are taken relative to the crop's mean displacement; the mesh covers [-pad, S + pad) at res
    cells per lattice unit."""
    B, _, S = psi.shape[:3]
    q = torch.arange(S, device=psi.device, dtype=psi.dtype) + 0.5
    qg = torch.stack(torch.meshgrid(q, q, q, indexing='ij'), 0)[None]
    x = qg + psi - psi.mean((2, 3, 4), keepdim=True) + dpsi
    pos = (x + pad) * res
    return cic_paint(pos.flatten(2).transpose(1, 2), res * (S + 2 * pad))


class Loss:
    def __init__(self, sig_dpsi, sig_dv, res=2, pad=24, w_eul=1.0):
        self.sig_dpsi, self.sig_dv, self.res, self.pad, self.w_eul = sig_dpsi, sig_dv, res, pad, w_eul

    def parts(self, pred, inp, tgt):
        """pred, tgt (B, 6, S, S, S) in data units; inp the input crop cut to S (B, 9, S, S, S)"""
        pred, tgt = pred.float(), tgt.float()
        l_lag = ((pred[:, :3] - tgt[:, :3]) ** 2).mean() / self.sig_dpsi ** 2
        l_vel = ((pred[:, 3:] - tgt[:, 3:]) ** 2).mean() / self.sig_dv ** 2
        psi = inp[:, :3].float()
        n_p = eulerian_counts(psi, pred[:, :3], self.res, self.pad)
        with torch.no_grad():
            n_t = eulerian_counts(psi, tgt[:, :3], self.res, self.pad)
        l_eul = ((torch.log1p(n_p) - torch.log1p(n_t)) ** 2).mean()
        return l_lag, l_vel, l_eul

    def __call__(self, pred, inp, tgt):
        l_lag, l_vel, l_eul = self.parts(pred, inp, tgt)
        return torch.log(l_lag) + torch.log(l_vel) + self.w_eul * torch.log(l_eul), (l_lag, l_vel, l_eul)
