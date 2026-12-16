"""Minimal reader for FastPM bigfile blocks (no bigfile package needed)."""
import os, numpy as np

def read_block(path):
    hdr = {}
    files = []
    with open(os.path.join(path, 'header')) as f:
        for line in f:
            k, v = line.split(':', 1)
            if k.strip().isdigit():
                n = int(v.split(':')[0])
                files.append((k.strip(), n))
            else:
                hdr[k.strip()] = v.strip()
    dt = np.dtype(hdr['DTYPE'])
    nmemb = int(hdr['NMEMB'])
    parts = [np.fromfile(os.path.join(path, name), dtype=dt, count=n * nmemb) for name, n in files]
    a = np.concatenate(parts) if parts else np.zeros(0, dt)
    return a.reshape(-1, nmemb) if nmemb > 1 else a

def read_attrs(path):
    out = {}
    fn = os.path.join(path, 'attr-v2')
    if not os.path.exists(fn):
        return out
    for line in open(fn):
        name, dt, n, _hex, rest = line.split(' ', 4)
        val = rest.split('#HUMANE')[1].strip()
        out[name] = val
    return out


def write_block(path, arr, attr_lines=None):
    """Write one bigfile block (single data file; checksums written as 0, readers do not verify them).
    attr_lines: raw lines for attr-v2 (e.g. copied from another block), or None."""
    os.makedirs(path, exist_ok=True)
    arr = np.ascontiguousarray(arr)
    nmemb = 1 if arr.ndim == 1 else arr.shape[1]
    n = arr.shape[0]
    dt = arr.dtype.newbyteorder('<') if arr.dtype.byteorder == '>' else arr.dtype
    arr.astype(dt).tofile(os.path.join(path, '000000'))
    with open(os.path.join(path, 'header'), 'w') as f:
        f.write('DTYPE: %s\nNMEMB: %d\nNFILE: 1\n000000: %d : 0 : 0\n' % (dt.str, nmemb, n))
    with open(os.path.join(path, 'attr-v2'), 'w') as f:
        if attr_lines:
            f.writelines(attr_lines)
