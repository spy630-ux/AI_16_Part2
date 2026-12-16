"""test 사진과 조합 사진이 같은 사진인지 검사 (32x32 흑백 축소 후 평균 절대 차이).
usage: python -I overlap.py <repo>   -> 가장 가까운 짝과 거리 분포를 출력, data/combo/test_overlap.csv 저장
기준: 대회 train 사진끼리(같은 조합, 다른 각도)의 최소 거리와 비교해서 그보다 확실히 작으면 같은 사진.
"""
import os, sys
import cv2, numpy as np

R = sys.argv[1]


def sig(p):
    im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)  # 한글 경로
    return cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()


def load(d):
    fs = sorted(os.listdir(d))
    return fs, np.stack([sig(os.path.join(d, f)) for f in fs])


tf, T = load(f'{R}/data/test_images')
cf, C = load(f'{R}/data/combo/images')
rf, Rr = load(f'{R}/data/train_images')

def nearest(A, B):
    out = []
    for a in A:
        d = np.abs(B - a).mean(1)
        j = int(d.argmin()); out.append((j, float(d[j])))
    return out

tc = nearest(T, C)
dist = np.array([d for _, d in tc])
print('test -> combo 최소거리: min %.2f  1%% %.2f  50%% %.2f' % (dist.min(), *np.percentile(dist, [1, 50])))
rr = []  # train -> 다른 train (같은 사진 빼고)
for i, a in enumerate(Rr):
    d = np.abs(Rr - a).mean(1); d[i] = 1e9; rr.append(d.min())
print('train -> 다른 train 최소거리: min %.2f  50%% %.2f' % (min(rr), np.median(rr)))
tr = np.array([d for _, d in nearest(T, Rr)])
print('test -> train 최소거리: min %.2f  50%% %.2f' % (tr.min(), np.median(tr)))
with open(f'{R}/data/combo/test_overlap.csv', 'w', encoding='utf-8') as f:
    f.write('test,combo,dist\n')
    for t, (j, d) in zip(tf, tc):
        f.write(f'{t},{cf[j]},{d:.3f}\n')
