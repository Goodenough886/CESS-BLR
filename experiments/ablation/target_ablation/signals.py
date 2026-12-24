from pathlib import Path
import os,csv,numpy as np
from scipy.signal import resample_poly
FS=200
N=6000
from functools import lru_cache
from scipy import signal
EXT_CACHE=Path(os.environ['CESS_EXT_CACHE'])

def band(x, lo=0.5, hi=40.0):
    sos = signal.butter(4, [lo, hi], fs=FS, btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, x)


def low(x):
    return signal.sosfiltfilt(signal.butter(4, 8.0, fs=FS, output="sos"), x)


def preprocess(x, fs):
    x = np.asarray(x, float)
    assert np.isfinite(x).all() and x.std() > 0
    return band(signal.resample_poly(x - x.mean(), FS, fs))


def edf_fp1(f: Path):
    z = f.read_bytes()
    n = int(z[252:256])
    start = int(z[184:192])
    assert n == 65 and start == 256 + 256 * n
    a = 256

    def fields(width):
        nonlocal a
        v = [z[a + j * width:a + (j + 1) * width].decode("latin1").strip() for j in range(n)]
        a += n * width
        return v

    label, _, unit, pmin, pmax, dmin, dmax, _, nsamp, _ = [fields(w) for w in [16, 80, 8, 8, 8, 8, 8, 80, 8, 32]]
    j = [v.lower().strip(".") for v in label].index("fp1")
    ns = list(map(int, nsamp))
    assert unit[j] == "uV" and ns[j] / float(z[244:252]) == 160
    raw = np.frombuffer(z, dtype="<i2", offset=start).reshape(int(z[236:244]), sum(ns))
    k = sum(ns[:j])
    q = raw[:, k:k + ns[j]].ravel().astype(float)
    p0, p1, d0, d1 = [float(v[j]) for v in [pmin, pmax, dmin, dmax]]
    return p0 + (q - d0) * ((p1 - p0) / (d1 - d0))


@lru_cache(256)
def mm(i, r):
    f = EXT_CACHE / "MMIDB" / f"S{i:03d}R{r:02d}.edf"
    x = preprocess(edf_fp1(f), 160)[10 * FS:40 * FS].copy()
    assert x.size == N and np.isfinite(x).all() and x.std() > 0
    return x


def detect_eog(e):
    z = low(e)
    z -= np.median(z)
    h = max(50.0, 5.0 * 1.4826 * np.median(abs(z)))
    peaks = signal.find_peaks(abs(z), height=h, distance=120)[0]
    return z, peaks, h



def snippets(i):
    def path(key):return EXT_CACHE/'ERP'/f'sub-{i:03d}_task-P3_{key}'
    def table(key):
        with path(key).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f,delimiter='	'))
    names=[r['name'] for r in table('channels.tsv')]
    first=next(r['onset'] for r in table('events.tsv') if r['trial_type']=='stimulus')
    start=round(FS*float(first))+6*N
    a=np.memmap(path('eeg.fdt'),dtype='<f4',mode='r').reshape(-1,len(names))
    eye=a[:,names.index('FP2')].astype(float)-a[:,names.index('VEOG_lower')].astype(float)
    u=resample_poly(eye-eye.mean(),FS,1024)
    wave,q,_=detect_eog(band(u)[start:])
    ps=[int(p) for p in q if p>=80 and p+80<wave.size and abs(wave[p])<=500][:6]
    pieces=[]
    for p in ps:
        v=u[start+p-44:start+p+65].copy()
        v-=np.linspace(v[0],v[-1],len(v))
        v*=signal.windows.tukey(len(v),.35)
        if abs(v[44])>=.5*abs(v).max() and abs(v[44])>=25.:
            pieces.append(v/v[44])
    return pieces
