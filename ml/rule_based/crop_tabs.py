# -*- coding: utf-8 -*-
"""탭(단자) 크롭 도구 - ok/ng 촬영 사진에서 탭을 하나씩 잘라 ViT 학습용 이미지로 만든다.

사용법 (이 파일이 있는 폴더에서):
    python crop_tabs.py              새로 추가된 사진만 처리 (이미 처리한 사진은 건너뜀)
    python crop_tabs.py --review     검출 박스를 그린 확인용 이미지도 crop_review/ 에 저장
    python crop_tabs.py --out D:\\x   결과를 다른 폴더에 생성 (원본 사진은 --root 에서 읽음)

입력
    <root>/ok/*.png, <root>/ng/*.png   800x480 촬영 사진
    tab_template.npy                   탭 모양 템플릿 (이 파일과 같은 폴더에 있어야 함)

출력
    train/ok, train/ng                 사진 중앙에 가장 가까운 탭 1개. 사진이 들어 있던 폴더의 라벨을 따른다.
    unlabeled/from_ok_photo, ...       그 외 온전한 탭. 라벨 없음 (직접 분류 후 train 으로 옮겨 쓴다).
    crop_manifest.csv                  크롭 1개당 1행 (원본 사진, 좌표, 중앙 탭 여부 등)

규칙
    - 크롭 구도는 기준 샘플(탭 + 주변 여백, 99x151)과 같고, 224x224 로 맞춘다(비율 유지, 좌우 검정 여백).
    - 사진 경계에서 잘린 탭, 검정 폼에 가려진 탭, 빛 번짐으로 날아간 탭은 만들지 않는다.
    - 이미 있는 파일은 절대 덮어쓰지 않는다. crop_manifest.csv 에 있는 사진은 다시 처리하지 않는다.

주의
    - 검출 기준은 2026-11-12 촬영분 56장으로 맞춘 것이다. 카메라 거리·조명·해상도가 달라지면
      --review 로 박스를 확인하고, 실행 끝에 나오는 [확인 필요] 목록을 먼저 본다.
    - ok/ng 라벨이 '사진 중앙의 탭'에 대한 것이라는 전제로 동작한다.

필요 패키지: numpy, Pillow, torch
"""
import argparse
import collections
import csv
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

# ----------------------------------------------------------------------------- 기준값
TW, TH = 99, 151                                            # 기준 샘플 프레임 크기 (배율 1.0)
INNER = (13 / 99.0, 22 / 151.0, 77 / 99.0, 138 / 151.0)     # 프레임 안에서 탭 본체가 차지하는 영역
SCALES = [round(0.75 + 0.05 * i, 2) for i in range(17)]     # 탐색 배율 0.75 ~ 1.55
PAD = 32                                                    # 경계 근처 탭을 찾기 위한 가장자리 확장(px)

PEAK_MIN = 0.30          # 후보로 볼 최소 매칭 점수
MIN_SCORE = 0.45         # 채택 최소 점수 (배율 보정 후)
MIN_GRAY = 0.45          # 탭 본체 중 '회색·밝음' 픽셀 비율 하한
MAX_DARK = 0.20          # 탭 본체 중 어두운 픽셀 비율 상한 (폼 가림)
MAX_BLOWN = 0.40         # 탭 본체 중 하얗게 날아간 픽셀 비율 상한
MIN_MARGIN = 3.0         # 탭 본체가 사진 경계에서 떨어져 있어야 하는 최소 거리(px)
SCALE_PENALTY = 0.6      # 사진 기준 배율에서 0.05 넘게 벗어난 만큼 점수에서 깎는 비율

EXPECTED_SIZE = (800, 480)
FIELDS = ["file", "label", "source_photo", "photo_label", "tab_index", "is_centre_tab", "centre_dist_px",
          "x0", "y0", "x1", "y1", "crop_w", "crop_h", "clipped_by_photo_edge", "match_score"]
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")


# ----------------------------------------------------------------------------- 색 특징
def redness(rgb):
    """구리는 붉고 탭은 회색이다. (R-G)/밝기 를 탭/구리 구분 특징으로 쓴다."""
    f = rgb.astype(np.float64)
    R, G = f[..., 0], f[..., 1]
    mx = f.max(-1)
    mn = f.min(-1)
    r = np.clip((R - G) / np.maximum(mx, 40.0), -0.05, 0.30)
    r[mn > 243] = 0.0                 # 하얗게 날아간 픽셀은 색 정보가 없다
    return r


def graybright(rgb):
    f = rgb.astype(np.float64)
    mx = f.max(-1)
    mn = f.min(-1)
    r = (f[..., 0] - f[..., 1]) / np.maximum(mx, 1.0)
    return (r < 0.13) & (mx > 105) & (mn <= 243)


class Photo:
    def __init__(self, path):
        self.pil = Image.open(path).convert("RGB")
        rgb = np.asarray(self.pil)
        self.H, self.W = rgb.shape[:2]
        prgb = np.pad(rgb, ((PAD, PAD), (PAD, PAD), (0, 0)), mode="edge")
        self.red = redness(prgb)
        self.gb = graybright(prgb)
        self.mx = prgb.max(-1).astype(np.float64)
        self.mn = prgb.min(-1).astype(np.float64)
        self.PH, self.PW = self.red.shape
        self.fft = np.fft.rfft2(self.red)
        self.c1 = np.pad(np.cumsum(np.cumsum(self.red, 0), 1), ((1, 0), (1, 0)))
        self.c2 = np.pad(np.cumsum(np.cumsum(self.red * self.red, 0), 1), ((1, 0), (1, 0)))

    def ncc(self, tpl):
        """템플릿과의 정규화 상호상관(FFT). 결과 좌표는 확장된 사진 기준 프레임의 좌상단."""
        h, w = tpl.shape
        n = h * w
        t = tpl - tpl.mean()
        tn = np.sqrt((t * t).sum())
        oh, ow = self.PH - h + 1, self.PW - w + 1
        ft = np.fft.rfft2(t, s=(self.PH, self.PW))
        num = np.fft.irfft2(self.fft * np.conj(ft), s=(self.PH, self.PW))[:oh, :ow]
        bs = lambda c: c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w]
        s1, s2 = bs(self.c1), bs(self.c2)
        var = np.maximum(s2 - s1 * s1 / n, 0.0)
        out = num / (np.sqrt(np.maximum(var, 1e-12)) * max(tn, 1e-9))
        out[var / n < 0.03 ** 2] = 0.0        # 평탄한 영역(흰 배경, 폼)은 매칭 없음
        return out


# ----------------------------------------------------------------------------- 검출
def resize_tpl(tpl, s):
    w, h = max(8, round(TW * s)), max(8, round(TH * s))
    t = torch.from_numpy(tpl)[None, None].float()
    t = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
    return t[0, 0].numpy().astype(np.float64)


def local_peaks(m, kh, kw, thr):
    t = torch.from_numpy(m)[None, None].float()
    kh, kw = kh | 1, kw | 1
    mp = F.max_pool2d(F.max_pool2d(t, (kh, 1), 1, (kh // 2, 0)), (1, kw), 1, (0, kw // 2))
    ys, xs = np.nonzero(((t == mp) & (t > thr))[0, 0].numpy())
    return [(float(m[y, x]), int(x), int(y)) for y, x in zip(ys, xs)]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / float((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def inner_of(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return [b[0] + INNER[0] * w, b[1] + INNER[1] * h, b[0] + INNER[2] * w, b[1] + INNER[3] * h]


def features(ph, box):
    """프레임 하나에 대한 색 특징: 탭 본체(inner)와 그 주변(ring)."""
    ib = inner_of(box)
    X0, Y0, X1, Y1 = [int(round(v)) + PAD for v in ib]
    bx0, by0, bx1, by1 = [v + PAD for v in box]
    bx0, by0 = max(bx0, 0), max(by0, 0)
    inn = (slice(max(Y0, 0), Y1), slice(max(X0, 0), X1))
    ring = np.ones((by1 - by0, bx1 - bx0), bool)
    ring[max(Y0, 0) - by0:Y1 - by0, max(X0, 0) - bx0:X1 - bx0] = False
    rr = ph.red[by0:by1, bx0:bx1]
    sel = ring & (ph.mx[by0:by1, bx0:bx1] > 105) & (ph.mn[by0:by1, bx0:bx1] <= 243)
    return dict(
        gray=round(float(ph.gb[inn].mean()), 3),
        bright=round(float(np.median(ph.mx[inn])), 1),
        red_in=round(float(np.median(ph.red[inn])), 3),
        red_ring=round(float(np.median(rr[sel])) if sel.sum() > 50 else -1.0, 3),
        blown=round(float((ph.mn[inn] > 243).mean()), 3),
        margin=round(float(min(ib[0], ib[1], ph.W - ib[2], ph.H - ib[3])), 1),
    )


def find_peaks(ph, tpl):
    """모든 배율에서 매칭 후보를 모은다. (후보 목록, 후보가 부족할 때 쓸 대체 배율)"""
    per = {}
    for s in SCALES:
        t = resize_tpl(tpl, s)
        h, w = t.shape
        m = ph.ncc(t)
        ps = []
        for sc, x, y in local_peaks(m, h // 3, w // 3, PEAK_MIN):
            box = [x - PAD, y - PAD, x - PAD + w, y - PAD + h]
            d = dict(score=round(sc, 4), s=s, box=box)
            d.update(features(ph, box))
            ps.append(d)
        per[s] = ps

    def quality(s):
        v = sorted([p["score"] for p in per[s] if p["margin"] >= 0 and p["gray"] >= 0.35], reverse=True)[:4]
        v += [PEAK_MIN] * (4 - len(v))
        return float(np.mean(v))

    fallback = max(SCALES, key=quality)
    return [p for s in SCALES for p in per[s] if p["score"] >= 0.35], fallback


def select_tabs(ph, peaks, fallback_scale):
    """후보에서 온전한 탭만 고른다. (채택 목록, 탈락 목록, 사진 기준 배율)"""
    W, H = ph.W, ph.H
    mx = ph.mx[PAD:PAD + H, PAD:PAD + W]

    # 사진 기준 배율 = 확실하게 매칭된 탭들의 배율 중앙값
    conf = sorted([p for p in peaks if p["score"] >= 0.75 and p["gray"] >= 0.45 and p["margin"] >= 3],
                  key=lambda p: -p["score"])
    if len(conf) < 2:
        conf = sorted([p for p in peaks if p["score"] >= 0.6 and p["gray"] >= 0.45 and p["margin"] >= 3],
                      key=lambda p: -p["score"])
    ck = []
    for p in conf:
        if all(iou(p["box"], k["box"]) < 0.2 for k in ck):
            ck.append(p)
    s_ref = float(np.median([p["s"] for p in ck])) if ck else fallback_scale

    # 원근 때문에 한 사진 안에서도 탭 크기가 조금 다르다. 기준 배율 +-0.05 까지는 자유,
    # 그 이상 벗어나면 감점한다 (너무 꽉 차거나 큰 프레임, 잘린 탭에 대한 부분 매칭 방지).
    ps = []
    for p in peaks:
        p = dict(p)
        p["raw_score"] = p["score"]
        p["score"] = round(p["score"] - SCALE_PENALTY * max(0.0, abs(p["s"] - s_ref) - 0.05), 4)
        if (p["bright"] >= 100 or p["score"] >= 0.70) and p["score"] >= MIN_SCORE:
            ps.append(p)
    ps.sort(key=lambda p: -p["score"])
    keep = []
    for p in ps:
        ibp = inner_of(p["box"])
        if all(iou(p["box"], k["box"]) < 0.2 and iou(ibp, inner_of(k["box"])) < 0.05 for k in keep):
            keep.append(p)

    acc, rej = [], []
    for p in keep:
        ib = inner_of(p["box"])
        x0, y0, x1, y1 = [int(round(v)) for v in ib]
        sub = mx[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W)]
        p["dark"] = round(float((sub < 90).mean()), 3) if sub.size else 1.0
        p["cx"], p["cy"] = round((ib[0] + ib[2]) / 2, 1), round((ib[1] + ib[3]) / 2, 1)
        why = []
        # '온전한 탭' 판정은 보수적으로: 탭이 적어도 사진 기준 배율만큼은 크다고 보고 경계까지 거리를 잰다.
        g = max(1.0, (s_ref - 0.05) / p["s"])
        hw, hh = (ib[2] - ib[0]) / 2 * g, (ib[3] - ib[1]) / 2 * g
        p["margin"] = round(float(min(p["cx"] - hw, p["cy"] - hh, W - (p["cx"] + hw), H - (p["cy"] + hh))), 1)
        if p["margin"] < MIN_MARGIN:
            why.append("cut")
        # 구리빛이 비치거나 그늘진 탭은 회색 비율이 낮아도 점수가 높다. 폼·맨 구리는 회색 비율이 0 에 가깝다.
        if p["gray"] < MIN_GRAY and not (p["score"] >= 0.70 and p["gray"] >= 0.15):
            why.append("notgray")
        # 폼에 가려진 탭은 점수가 낮고, 온전하지만 어두운 탭은 점수가 높다.
        if p["dark"] >= 0.5 or (p["dark"] >= MAX_DARK and p["score"] < 0.72):
            why.append("occluded")
        if p["blown"] >= MAX_BLOWN:
            why.append("blown")
        # 진짜 탭은 주변 구리보다 뚜렷하게 덜 붉다. 빛 번진 맨 구리는 그렇지 않다.
        if p["red_ring"] >= 0 and p["red_ring"] - p["red_in"] < 0.06 and p["score"] < 0.70:
            why.append("flat")
        p["why"] = why
        (rej if why else acc).append(p)
    acc.sort(key=lambda p: (p["cy"], p["cx"]))
    return acc, rej, s_ref


# ----------------------------------------------------------------------------- 출력
def make_crop(pil, box, size):
    x0, y0, x1, y1 = box
    c = pil.crop((x0, y0, x1, y1))                         # 사진 밖으로 나간 부분은 검정이 된다
    nw = max(1, round(size * (x1 - x0) / float(y1 - y0)))
    c = c.resize((nw, size), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(c, ((size - nw) // 2, 0))
    return canvas


def save_review(ph, acc, rej, centre, path):
    m = PAD
    im = Image.new("RGB", (ph.W + 2 * m, ph.H + 2 * m), (40, 40, 40))
    im.paste(ph.pil, (m, m))
    d = ImageDraw.Draw(im)
    for p in rej:
        if p["gray"] < 0.45 and p["raw_score"] < 0.6:      # 폼·구리 같은 잡음 후보는 그리지 않는다
            continue
        b = p["box"]
        d.rectangle([m + b[0], m + b[1], m + b[2] - 1, m + b[3] - 1], outline=(255, 0, 255), width=1)
        d.text((m + b[0] + 3, m + b[3] - 13), ",".join(p["why"]), fill=(255, 0, 255))
    for i, p in enumerate(acc, 1):
        b = p["box"]
        col = (0, 255, 255) if p is centre else (0, 255, 0)
        d.rectangle([m + b[0], m + b[1], m + b[2] - 1, m + b[3] - 1], outline=col, width=3 if p is centre else 2)
        d.text((m + b[0] + 3, m + b[1] + 2), "t%02d %.2f%s" % (i, p["score"], " CENTER" if p is centre else ""), fill=col)
    im.save(path)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="ok/ng 사진에서 탭을 잘라 train/, unlabeled/ 를 만든다.")
    ap.add_argument("--root", default=here, help="ok/, ng/ 폴더가 있는 위치 (기본: 이 파일이 있는 폴더)")
    ap.add_argument("--out", default=None, help="train/, unlabeled/, crop_manifest.csv 를 만들 위치 (기본: --root)")
    ap.add_argument("--labels", nargs="+", default=["ok", "ng"], help="사진 폴더 이름 = 라벨 (기본: ok ng)")
    ap.add_argument("--size", type=int, default=224, help="출력 한 변 크기 (기본: 224)")
    ap.add_argument("--template", default=os.path.join(here, "tab_template.npy"), help="탭 템플릿 파일")
    ap.add_argument("--review", action="store_true", help="검출 박스를 그린 확인용 이미지를 crop_review/ 에 저장")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    out = os.path.abspath(args.out) if args.out else root

    if not os.path.exists(args.template):
        sys.exit("템플릿 파일이 없습니다: %s" % args.template)
    tpl = np.load(args.template)
    if tpl.shape != (TH, TW):
        sys.exit("템플릿 크기가 다릅니다: %s (기대값 %s)" % (tpl.shape, (TH, TW)))

    # 이미 처리한 사진 목록
    man_path = os.path.join(out, "crop_manifest.csv")
    done = set()
    if os.path.exists(man_path):
        with open(man_path, encoding="utf-8-sig", newline="") as f:
            rd = csv.DictReader(f)
            if rd.fieldnames != FIELDS:
                sys.exit("crop_manifest.csv 의 열 구성이 이 스크립트와 다릅니다. 파일을 확인하세요: %s" % man_path)
            done = set(r["source_photo"] for r in rd)

    photos = []
    for lab in args.labels:
        d = os.path.join(root, lab)
        if not os.path.isdir(d):
            print("[경고] 폴더가 없습니다: %s" % d)
            continue
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(IMG_EXT):
                photos.append((lab, f))
    todo = [(lab, f) for lab, f in sorted(photos) if "%s/%s" % (lab, f) not in done]
    print("사진 %d장 중 이미 처리됨 %d장, 이번에 처리할 사진 %d장" % (len(photos), len(photos) - len(todo), len(todo)))
    if not todo:
        return

    rows, notes = [], []
    counts = collections.Counter()
    for lab, fname in todo:
        key = "%s/%s" % (lab, fname)
        stem = os.path.splitext(fname)[0]
        ph = Photo(os.path.join(root, lab, fname))
        if (ph.W, ph.H) != EXPECTED_SIZE:
            notes.append("%s: 해상도 %dx%d (기준 %dx%d) - 검출이 부정확할 수 있음" % ((key, ph.W, ph.H) + EXPECTED_SIZE))
        peaks, fallback = find_peaks(ph, tpl)
        acc, rej, s_ref = select_tabs(ph, peaks, fallback)
        if not acc:
            notes.append("%s: 온전한 탭을 찾지 못함 - 크롭 없음" % key)
            print("%s: 탭 0개" % key)
            continue
        dist = lambda p: ((p["cx"] - ph.W / 2.0) ** 2 + (p["cy"] - ph.H / 2.0) ** 2) ** 0.5
        centre = min(acc, key=dist)
        ds = sorted(dist(p) for p in acc)

        plan = []
        for i, p in enumerate(acc, 1):
            is_c = p is centre
            rel = ("train/%s" % lab) if is_c else ("unlabeled/from_%s_photo" % lab)
            plan.append((i, p, is_c, rel, "%s_t%02d.png" % (stem, i)))
        clash = ["%s/%s" % (rel, name) for _, _, _, rel, name in plan if os.path.exists(os.path.join(out, rel, name))]
        if clash:
            notes.append("%s: 같은 이름의 파일이 이미 있어 건너뜀 (%s 등 %d개)" % (key, clash[0], len(clash)))
            print("%s: 건너뜀 (기존 파일 있음)" % key)
            continue

        for i, p, is_c, rel, name in plan:
            x0, y0, x1, y1 = p["box"]
            os.makedirs(os.path.join(out, rel), exist_ok=True)
            make_crop(ph.pil, p["box"], args.size).save(os.path.join(out, rel, name))
            counts[rel] += 1
            rows.append(dict(file="%s/%s" % (rel, name), label=lab if is_c else "", source_photo=key, photo_label=lab,
                             tab_index=i, is_centre_tab=int(is_c), centre_dist_px=round(dist(p)),
                             x0=x0, y0=y0, x1=x1, y1=y1, crop_w=x1 - x0, crop_h=y1 - y0,
                             clipped_by_photo_edge=int(x0 < 0 or y0 < 0 or x1 > ph.W or y1 > ph.H),
                             match_score=p["score"]))
        if args.review:
            os.makedirs(os.path.join(out, "crop_review"), exist_ok=True)
            save_review(ph, acc, rej, centre, os.path.join(out, "crop_review", stem + ".png"))

        # 중앙 탭(=라벨이 붙는 탭)이 애매한 경우는 사람이 확인하도록 알린다
        ci = acc.index(centre) + 1
        if ds[0] > 80:
            notes.append("%s: 중앙 탭 t%02d 이 사진 중심에서 %dpx 떨어져 있음" % (key, ci, round(ds[0])))
        if len(ds) > 1 and ds[1] - ds[0] < 15:
            notes.append("%s: 중심에서 비슷한 거리의 탭이 2개 (%d, %dpx) - 중앙 탭 t%02d 확인 필요" % (key, round(ds[0]), round(ds[1]), ci))
        if centre["score"] < 0.55:
            notes.append("%s: 중앙 탭 t%02d 의 매칭 점수가 낮음 (%.2f)" % (key, ci, centre["score"]))
        print("%s: 탭 %d개, 중앙 탭 t%02d (중심에서 %dpx)" % (key, len(acc), ci, round(ds[0])))

    if rows:
        new_file = not os.path.exists(man_path)
        os.makedirs(out, exist_ok=True)
        with open(man_path, "a", newline="", encoding="utf-8-sig" if new_file else "utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                w.writeheader()
            w.writerows(rows)
    print("-" * 60)
    for k in sorted(counts):
        print("%-28s +%d" % (k, counts[k]))
    print("새로 만든 크롭 %d개 -> %s" % (len(rows), out))
    if notes:
        print("[확인 필요] %d건" % len(notes))
        for n in notes:
            print("  - " + n)


if __name__ == "__main__":
    main()
