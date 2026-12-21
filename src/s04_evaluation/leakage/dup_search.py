"""중복 이미지 탐지: 대회 train(196장)·val(34장) vs AI Hub 조합(10,323장).
pHash 해밍거리 + ResNet50(ImageNet) 임베딩 코사인 유사도로 가장 비슷한 쌍을 찾고, 눈으로 볼 그림을 만든다.
사용: python dup_search.py <train_base.txt> <val 이미지 폴더> <data/combo/train_combo.txt> <out_dir>
결과: top50_emb.csv, twins.csv(같은 트레이 쌍), emb_top10.jpg, phash_top10.jpg, val_twins.jpg

'같은 트레이 쌍' 어림 규칙: K-코드가 1개만 다르고, 촬영 조건(파일명 뒤쪽)이 같고, pHash 해밍거리 10 이하.
AI Hub는 한 트레이에서 알약을 하나씩 바꿔 가며 찍어서, 이런 쌍은 배경·알약 위치가 거의 같다."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torchvision as tv
from PIL import Image, ImageDraw
from scipy.fft import dct
from torch.utils.data import DataLoader, Dataset

HAM_MAX = 10
TF = tv.transforms.Compose([tv.transforms.Resize((224, 224)), tv.transforms.ToTensor(),
                            tv.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def phash(im):
    a = np.asarray(im.convert('L').resize((32, 32), Image.LANCZOS), dtype=np.float32)
    d = dct(dct(a, axis=0, norm='ortho'), axis=1, norm='ortho')[:8, :8].ravel()
    return d > np.median(d[1:])


class DS(Dataset):
    def __init__(self, paths): self.paths = paths
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert('RGB')
        return TF(im), torch.from_numpy(phash(im))


def features(model, paths):
    E, H = [], []
    with torch.no_grad():
        for x, h in DataLoader(DS(paths), batch_size=64, num_workers=4):
            E.append(torch.nn.functional.normalize(model(x.cuda().half()).float(), dim=1).cpu())
            H.append(h)
    return torch.cat(E), torch.cat(H).numpy()


def kcodes(p): return set(Path(p).name.split('_')[0][2:].split('-'))
def shot(p): return Path(p).name.split('_', 1)[1]  # 촬영 조건 (각도 등)


def twins(refs, combo, ham, sim, split):
    rows = []
    for j, r in enumerate(refs):
        kr = kcodes(r)
        for i, c in enumerate(combo):
            kc = kcodes(c)
            if shot(r) == shot(c) and len(kr) == len(kc) and len(kr & kc) == len(kr) - 1 and ham[i, j] <= HAM_MAX:
                rows.append((split, Path(r).name, Path(c).name, int(ham[i, j]), round(float(sim[i, j]), 4)))
    return rows


def montage(pairs, out, W=300):
    H = int(W * 1280 / 976)
    img = Image.new('RGB', (2 * (2 * W + 20), (len(pairs) + 1) // 2 * (H + 24)), 'white')
    dr = ImageDraw.Draw(img)
    for n, (a, b, label) in enumerate(pairs):
        x, y = (n % 2) * (2 * W + 20), (n // 2) * (H + 24)
        for t, p in enumerate((a, b)):
            img.paste(Image.open(p).convert('RGB').resize((W, H)), (x + t * W, y + 22))
        dr.text((x + 4, y + 4), label, fill='black')
    img.save(out, quality=85)


def main():
    base_txt, val_dir, combo_txt, out = sys.argv[1:5]
    read = lambda f: [l.strip() for l in open(f, encoding='utf-8') if l.strip()]
    base, combo = read(base_txt), read(combo_txt)
    val = sorted(str(p) for p in Path(val_dir).glob('*.png'))
    os.makedirs(out, exist_ok=True)

    m = tv.models.resnet50(weights=tv.models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = torch.nn.Identity()
    m = m.cuda().eval().half()
    Eb, Hb = features(m, base); Ev, Hv = features(m, val); Ec, Hc = features(m, combo)
    sim_b, sim_v = (Ec @ Eb.T).numpy(), (Ec @ Ev.T).numpy()  # combo x ref
    ham_b = (Hc[:, None] != Hb[None]).sum(-1)
    ham_v = (Hc[:, None] != Hv[None]).sum(-1)
    print('train 쌍', sim_b.size, '임베딩 최대', round(float(sim_b.max()), 4), 'pHash 최소', int(ham_b.min()))
    print('pHash<=4', int((ham_b <= 4).sum()), '<=8', int((ham_b <= 8).sum()),
          'cos>0.95', int((sim_b > 0.95).sum()), '>0.93', int((sim_b > 0.93).sum()))

    # 조합 사진마다 가장 비슷한 대회 사진 1장 -> 상위 50쌍
    nn_j = sim_b.argmax(1)
    top = np.argsort(-sim_b[np.arange(len(combo)), nn_j])[:50]
    t50 = pd.DataFrame([(k + 1, round(float(sim_b[i, nn_j[i]]), 4), int(ham_b[i, nn_j[i]]),
                         len(kcodes(base[nn_j[i]]) & kcodes(combo[i])), Path(base[nn_j[i]]).name, Path(combo[i]).name)
                        for k, i in enumerate(top)], columns=['rank', 'cos', 'phash_ham', '공통K코드수', '대회', '조합'])
    t50.to_csv(f'{out}/top50_emb.csv', index=False, encoding='utf-8-sig')
    montage([(base[nn_j[i]], combo[i], f'#{k + 1} cos {sim_b[i, nn_j[i]]:.3f} ham {ham_b[i, nn_j[i]]}')
             for k, i in enumerate(top[:10])], f'{out}/emb_top10.jpg')
    ph = np.argsort(ham_b, axis=None, kind='stable')[:10]
    montage([(base[j], combo[i], f'ham {ham_b[i, j]} cos {sim_b[i, j]:.3f}')
             for i, j in zip(*np.unravel_index(ph, ham_b.shape))], f'{out}/phash_top10.jpg')

    rows = twins(base, combo, ham_b, sim_b, 'train') + twins(val, combo, ham_v, sim_v, 'val')
    tw = pd.DataFrame(rows, columns=['split', '대회', '조합', 'phash_ham', 'cos'])
    tw.to_csv(f'{out}/twins.csv', index=False, encoding='utf-8-sig')
    for s, n in (('train', len(base)), ('val', len(val))):
        t = tw[tw.split == s]
        print(f'{s}: 같은 트레이 쌍 {len(t)}, 대회 사진 {t["대회"].nunique()}/{n}, 조합 사진 {t["조합"].nunique()}')
    first = tw[tw.split == 'val'].drop_duplicates('대회')
    first = first.iloc[::max(1, len(first) // 10)][:10]
    vd, cd = Path(val_dir), {Path(c).name: c for c in combo}
    montage([(str(vd / a), cd[b], f'val {a[2:24]}  combo {b[2:24]}') for a, b in zip(first['대회'], first['조합'])],
            f'{out}/val_twins.jpg')


if __name__ == '__main__':  # Windows DataLoader 워커
    main()
