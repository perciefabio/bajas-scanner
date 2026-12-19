"""Bajas-Scanner Auswertung: liest die Export-ZIP der App und macht daraus Tiefenkarte + Bajas-Liste.
Aufruf: python3 auswertung.py export.zip [wahrheit.json] -> ergebnis.json"""
import sys, io, json, zipfile, math, csv
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.interpolate import griddata
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

zpath = sys.argv[1]
truth = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
z = zipfile.ZipFile(zpath)
ses = json.loads(z.read('session.json'))
cal = ses['kalibrierung']; RANGE = cal['tiefe_unten_m']; SKIP = cal.get('oben_ignoriert_prozent', 6); THR = cal.get('empfindlichkeit', 60)
F = ses['feld']; LAT0, LON0 = F['lat'], F['lon']
KLAT = 110540.0; KLON = 111320.0 * math.cos(math.radians(LAT0))
def to_xy(lat, lon): return (np.asarray(lon) - LON0) * KLON, (np.asarray(lat) - LAT0) * KLAT
def to_ll(x, y): return LAT0 + y / KLAT, LON0 + x / KLON

rows = list(csv.DictReader(io.TextIOWrapper(z.open('track.csv'), 'utf-8'), delimiter=';'))
T = np.array([int(r['t_ms']) for r in rows], float)
TLAT = np.array([float(r['geber_lat'] or 'nan') for r in rows]); TLON = np.array([float(r['geber_lon'] or 'nan') for r in rows])
ok = np.isfinite(TLAT); T, TLAT, TLON = T[ok], TLAT[ok], TLON[ok]
frame_t = {int(r['bild'][7:13]): int(r['t_ms']) for r in rows if r['bild']}
frame_r = {int(r['bild'][7:13]): float(r.get('skala_m') or RANGE) for r in rows if r['bild']}   # Skala je Bild (Automatik am Plotter)

# ---------- 1. Grund in jedem Bild erkennen (alle Spalten) ----------
def bottoms(img, rng=None):
    a = img.astype(float); Hh, Ww, _ = a.shape
    y0 = int(Hh * SKIP / 100); ye = min(Hh, y0 + max(5, int((Hh - y0) * .25)))
    bg = np.median(a[y0:ye], axis=0)                     # Wasserfarbe pro Spalte
    dd = np.abs(a - bg[None]).sum(axis=2)
    m = (dd > THR).astype(np.int32); m[:y0] = 0
    w = max(6, round(Hh * .08))
    cs = np.vstack([np.zeros((1, Ww), np.int32), np.cumsum(m, axis=0)])
    ys = np.arange(Hh); e = np.minimum(Hh, ys + w)
    frac = (cs[e] - cs[ys]) / np.maximum(1, (e - ys))[:, None]
    hit = (m == 1) & (frac >= .8); hit[Hh - 3:] = False      # darunter fast alles Grund
    first = np.where(hit.any(axis=0), hit.argmax(axis=0), -1).astype(float)
    first[first < 0] = np.nan
    return first / Hh * (rng or RANGE)

keys = sorted(frame_t)
prof, small = {}, {}
for k in keys:
    img = np.asarray(Image.open(io.BytesIO(z.read(f'bilder/{k:06d}.jpg'))).convert('RGB'))
    prof[k] = bottoms(img, frame_r.get(k))
    g = img.astype(np.float32).mean(axis=2)
    g = g[int(g.shape[0] * .15):]
    small[k] = g[: g.shape[0] // 3 * 3].reshape(-1, 3, g.shape[1]).mean(axis=1)   # 3 Zeilen zusammengefasst
Wpx = len(prof[keys[0]])

# ---------- 2. Wie schnell läuft das Sonarbild? (Bildvergleich je Bildpaar) ----------
rate = {}
for a, b in zip(keys[:-1], keys[1:]):
    A, B = small[a], small[b]; dtb = (frame_t[b] - frame_t[a]) / 1000
    errs = [np.abs(A[:, s:] - B[:, :-s]).mean() for s in range(1, min(Wpx // 2, 80))]
    s = int(np.argmin(errs)) + 1
    if 0 < s < 79: rate[b] = s / dtb
rk = sorted(rate); rv = ndimage.median_filter(np.array([rate[k] for k in rk]), size=15, mode='nearest')
rate = dict(zip(rk, rv)); pxps = float(np.median(rv))
rate[keys[0]] = rate.get(keys[1], pxps)

# ---------- 3. Jede Bildspalte bekommt Zeit und Position ----------
obs_t, obs_d = [], []
for k in keys:
    p = prof[k]; x = np.arange(Wpx)
    tt = frame_t[k] - (Wpx - 1 - x) / rate.get(k, pxps) * 1000
    m = np.isfinite(p) & (tt >= T[0])
    obs_t.append(tt[m]); obs_d.append(p[m])
obs_t = np.concatenate(obs_t); obs_d = np.concatenate(obs_d)
bins = np.round((obs_t - T[0]) / 500).astype(int)          # 0,5-s-Raster, Median über alle Bilder
order = np.argsort(bins); bins, dsort = bins[order], obs_d[order]
ub, idx = np.unique(bins, return_index=True)
dmed = np.array([np.median(c) for c in np.split(dsort, idx[1:])])
ts = T[0] + ub * 500.0
# Ausreißer entlang der Spur raus
roll = ndimage.median_filter(dmed, size=9, mode='nearest')
good = np.abs(dmed - roll) < 2.5
ts, dmed = ts[good], dmed[good]
lat = np.interp(ts, T, TLAT); lon = np.interp(ts, T, TLON)
X, Y = to_xy(lat, lon)
nobs_frames = len(obs_d)

# ---------- 4. Tiefenkarte ----------
S = F['size']; CELL = 2.0; half = S / 2 + 10
gx = np.arange(-half, half + CELL, CELL); gy = np.arange(-half, half + CELL, CELL)
GX, GY = np.meshgrid(gx, gy)
D = griddata((X, Y), dmed, (GX, GY), method='linear')
dist, _ = cKDTree(np.c_[X, Y]).query(np.c_[GX.ravel(), GY.ravel()])
D[dist.reshape(D.shape) > 11.5] = np.nan
valid = np.isfinite(D)
w = ndimage.gaussian_filter(valid.astype(float), 1.0)
Ds = ndimage.gaussian_filter(np.where(valid, D, 0), 1.0) / np.maximum(w, 1e-6)
Ds[~valid] = np.nan

# ---------- 5. Bajas finden ----------
_, ind = ndimage.distance_transform_edt(~valid, return_indices=True)
Dfill = Ds[ind[0], ind[1]]
bg = ndimage.percentile_filter(Dfill, 75, size=int(64 / CELL))     # Umgebungstiefe (eher tief)
bg = ndimage.uniform_filter(bg, size=9)
res = bg - Dfill; res[~valid] = 0                                    # wie weit ragt es raus
peaks = (res == ndimage.maximum_filter(res, size=int(24 / CELL))) & (res >= 2.0) & valid
found = []
lab, _ = ndimage.label(res >= 1.5)
for j, i in zip(*np.nonzero(peaks)):
    x, y = gx[i], gy[j]
    if abs(x) > S / 2 + 5 or abs(y) > S / 2 + 5: continue
    r = int(5 / CELL); win = Ds[max(0, j - r):j + r + 1, max(0, i - r):i + r + 1]
    top = float(np.nanmin(win))
    area = float((lab == lab[j, i]).sum() * CELL * CELL) if lab[j, i] else 0.0
    la, lo = to_ll(x, y)
    found.append({'x': float(x), 'y': float(y), 'lat': la, 'lon': lo, 'tiefe_oben_m': round(top, 1),
                  'hoehe_m': round(float(res[j, i]), 1), 'umgebung_m': round(float(bg[j, i]), 1), 'flaeche_m2': round(area)})
found.sort(key=lambda b: -b['hoehe_m'])
for n_, b in enumerate(found, 1): b['nr'] = n_

# ---------- 6. Vergleich mit den versteckten Bajas ----------
cmp = []
if truth:
    for t in truth:
        dists = [math.hypot(b['x'] - t['x'], b['y'] - t['y']) for b in found]
        k = int(np.argmin(dists)) if dists else -1
        hit = k >= 0 and dists[k] <= 15
        cmp.append({**t, 'gefunden': hit, 'nr': found[k]['nr'] if hit else None, 'abstand_m': round(dists[k], 1) if hit else None})

# ---------- 7. Höhenlinien + Export ----------
cs = plt.contour(gx, gy, np.ma.masked_invalid(Ds), levels=np.arange(10, 60, 2))
contours = []
for lev, segs in zip(cs.levels, cs.allsegs):
    for sgm in segs:
        if len(sgm) < 4: continue
        sgm = sgm[::2] if len(sgm) > 40 else sgm
        contours.append({'d': float(lev), 'p': [[round(float(a), 1), round(float(b), 1)] for a, b in sgm]})
marks = list(csv.DictReader(io.TextIOWrapper(z.open('marken.csv'), 'utf-8'), delimiter=';'))
mk = []
for m in marks:
    mx, my = to_xy(float(m['lat']), float(m['lon'])); mk.append({'nr': int(m['nr']), 'art': m['art'], 'x': round(float(mx), 1), 'y': round(float(my), 1), 'd': float(m['tiefe_m'] or 'nan')})
tx, ty = to_xy(TLAT, TLON)
out = {'feld': F, 'cell': CELL, 'x0': float(gx[0]), 'y0': float(gy[0]), 'nx': len(gx), 'ny': len(gy),
       'grid': [[None if not np.isfinite(v) else round(float(v), 1) for v in row] for row in Ds],
       'track': [[round(float(a), 1), round(float(b), 1)] for a, b in zip(tx[::6], ty[::6])],
       'bajas': found, 'vergleich': cmp, 'marken': mk, 'konturen': contours,
       'stats': {'messpunkte': len(rows), 'bilder': len(keys), 'bildspalten': int(nobs_frames), 'tiefenpunkte': int(len(dmed)),
                 'px_pro_s': round(pxps, 2), 'dauer_min': round((T[-1] - T[0]) / 60000), 'flaeche_vermessen_m2': int(valid.sum() * CELL * CELL),
                 'tiefe_min': round(float(np.nanmin(Ds)), 1), 'tiefe_max': round(float(np.nanmax(Ds)), 1)}}
json.dump(out, open('ergebnis.json', 'w'), separators=(',', ':'))
print(json.dumps(out['stats'], indent=1))
for b in found: print(b)
for c in cmp: print(c['name'], c['hoehe_m'], 'gefunden' if c['gefunden'] else 'NICHT', c['nr'], c['abstand_m'])
