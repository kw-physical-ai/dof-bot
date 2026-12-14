"""Learn pickup templates from reviewed field scenes. Output image candidates only."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


RADII = {"paper": 42, "vinyl": 64, "plastic": 30}


def features(path):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != (480, 640):
        raise ValueError("Expected a 640x480 overhead image")
    # Suppress the black gripper and saturated pads before computing gradients.
    raw = gray
    gray = np.maximum(gray, 125)
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.5)
    contrast = smooth - cv2.GaussianBlur(smooth, (0, 0), 12)
    contrast[cv2.dilate((gray <= 125).astype(np.uint8), np.ones((15,15),np.uint8)) > 0] = 0
    return cv2.merge([cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)
                      for im in (np.clip(contrast, -24, 24), raw.astype(np.float32))])


def knot_texture(scene):
    # Both thin lobes produce edge energy, even when their folds change polarity.
    return cv2.GaussianBlur(np.abs(scene), (0, 0), 2.5)


def train(folders):
    bank = {name: [] for name in RADII}
    for folder in folders:
        scene = features(folder / "before.jpg")
        scene = scene[:, :, 0]
        labels = json.loads((folder / "plan.json").read_text())["objects"]
        vinyl = knot_texture(scene)
        for name, (x, y) in labels.items():
            r = RADII[name] // 2
            for angle in range(0, 360, 15) if name == "vinyl" else (0,):
                transform = cv2.getRotationMatrix2D((x / 2, y / 2), angle, 1)
                transform[:, 2] += [r - x / 2, r - y / 2]
                source = vinyl if name == "vinyl" else scene
                bank[name].append(cv2.warpAffine(source, transform, (2*r+1, 2*r+1)))
    if not all(bank.values()):
        raise ValueError("Missing reviewed material")
    return {name: np.stack(templates) for name, templates in bank.items()}


def board_support(gray):
    # Select the large connected light work surface, filling holes from objects.
    light = (gray > 135).astype(np.uint8)
    light = cv2.morphologyEx(light, cv2.MORPH_OPEN, np.ones((7,7), np.uint8))
    contours, _ = cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(light)
    if contours:
        board = max(contours, key=cv2.contourArea)
        if cv2.contourArea(board) >= .35 * gray.size:
            cv2.drawContours(mask, [cv2.convexHull(board)], -1, 1, -1)
    return cv2.erode(mask, np.ones((9,9),np.uint8)).astype(bool)


def locate(scene, bank, excluded=(), *, preview=False):
    texture, gray = cv2.split(scene)
    pad = 32 if preview else 0
    if pad:
        texture,gray = [cv2.copyMakeBorder(x,pad,pad,pad,pad,cv2.BORDER_REFLECT_101) for x in (texture,gray)]
    support = board_support(gray)
    if pad:
        support[:pad,:]=support[-pad:,:]=False
        support[:,:pad]=support[:,-pad:]=False
    result = {}
    for name, radius in RADII.items():
        source = knot_texture(texture) if name == "vinyl" else texture
        scores = np.maximum.reduce([cv2.matchTemplate(source, t, cv2.TM_CCOEFF_NORMED)
                                    for t in bank[name]])
        r = radius // 2
        means = cv2.blur(gray, (7, 7))
        valid = cv2.erode(gray, (np.ones((9,9),np.uint8))) > 85
        valid &= (means > 128) & support
        if name == "vinyl":
            # Downweight isolated boundaries and low-texture knot centers.
            density = cv2.blur(source, (49, 49))[r:-r, r:-r]
            scores *= np.minimum(1., density / 3)
            scores *= np.minimum(1., cv2.blur(source, (9, 9))[r:-r, r:-r] / 4)
        if name == "paper":
            edges = cv2.absdiff(gray, cv2.GaussianBlur(gray, (0, 0), 1.5))
            density = cv2.blur(np.minimum(edges, 16), (33, 33))[r:-r, r:-r]
            scores = density / 12 + .15 * scores
        scores[~valid[r:-r, r:-r]] = -1
        for px, py in excluded:
            cv2.circle(scores, (round(px / 2)+pad-r, round(py / 2)+pad-r), 25 + (16 if name == "paper" else 0), -1., -1)
        if name+"_detail" in bank:
            detail=np.maximum.reduce([cv2.matchTemplate(texture,t,cv2.TM_CCOEFF_NORMED)
                                      for t in bank[name+"_detail"]])
            detail[scores<0]=-1
            peak=float(detail.max())
            unique=False
            if name=="paper" and .76<=peak<.84:
                alternate=detail.copy()
                cv2.circle(alternate,cv2.minMaxLoc(detail)[3],r,-1.,-1)
                unique=peak-float(alternate.max())>=.22
            if peak>=.84 or unique:
                scores=detail
        _, peak, _, (u, v) = cv2.minMaxLoc(scores)
        cv2.circle(scores, (u, v), radius // 2, -1, -1)
        result[name] = dict(pixel=[2*(u-pad)+radius, 2*(v-pad)+radius], score=round(peak, 3),
                            margin=round(peak-float(scores.max()), 3))
    return result



def rim_center(gray, pixel):
    center = _fit_rim(gray, pixel)
    if center is not None:
        return center
    # White PET on a white board. Require agreement at two contrast settings.
    fits = [_fit_rim(cv2.createCLAHE(clipLimit=c, tileGridSize=(8, 8)).apply(gray), pixel)
            for c in (1.5, 2.0)]
    if None in fits or np.linalg.norm(np.subtract(*fits)) > 2:
        fits = [_fit_rim(cv2.createCLAHE(clipLimit=c, tileGridSize=(8,8)).apply(gray),pixel)
                for c in (3.,4.)]
        if None in fits or np.linalg.norm(np.subtract(*fits)) > 2:
            return None
    return np.rint(np.mean(fits, axis=0)).astype(int).tolist()


def _fit_rim(gray, pixel):
    """Fit the visible lip of this upright bottle at the surveyed 640x480 scale."""
    x, y = map(round, pixel)
    if not (34 <= x < 606 and 34 <= y < 446):
        return None
    crop = gray[y-33:y+34, x-33:x+34]
    smooth = cv2.GaussianBlur(crop, (5, 5), 1.1)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    angles = np.arange(48) * np.pi / 24
    rotation = np.linspace(0, np.pi, 12, endpoint=False)[:, None, None]
    rx, ry = np.array([[11, 14], [12, 15], [13, 16], [14, 16], [15, 16]]).T[:, :, None]
    u, v = rx*np.cos(angles), ry*np.sin(angles)
    dx = (u*np.cos(rotation) - v*np.sin(rotation)).reshape(-1, 48)
    dy = (u*np.sin(rotation) + v*np.cos(rotation)).reshape(-1, 48)
    i, j = np.mgrid[-9:10, -9:10].reshape(2, -1, 1, 1)
    xx = np.rint(33 + dx + i).astype(int)
    yy = np.rint(33 + dy + j).astype(int)
    # Reward edge support around the whole lip, including its weakest sectors.
    radial = abs(gx[yy, xx]*dx + gy[yy, xx]*dy) / np.hypot(dx, dy)
    sectors = np.minimum(radial, 45).reshape(len(i), -1, 8, 6).mean(axis=3)
    quality = .7*sectors.mean(axis=2) + .3*np.sort(sectors, axis=2)[:, :, :3].mean(axis=2)
    idx, shape = np.unravel_index(quality.argmax(), quality.shape)
    shift = [int(i[idx, 0, 0]), int(j[idx, 0, 0])]
    if quality.max() < 30 or sectors[idx, shape].min() < 13 or max(map(abs, shift)) == 9:
        return None
    return [x + shift[0], y + shift[1]]


def review(first, second, bank, excluded=(), *, preview=False):
    if first.read_bytes() == second.read_bytes():
        raise ValueError("Need two distinct overhead captures")
    pair = [locate(features(path), bank, excluded, preview=preview) for path in (first, second)]
    result = pair[-1]
    # A low-confidence match on the same object is not a second pickup.
    def credible(name):
        threshold = .76 if name == "vinyl" else .5
        return all(f[name]["score"] >= threshold and f[name]["margin"] >= .1 for f in pair)

    for name, item in result.items():
        stable = np.linalg.norm(np.subtract(item["pixel"], pair[0][name]["pixel"])) <= 5
        distinct = all(np.linalg.norm(np.subtract(item["pixel"], other["pixel"])) > 54
                       for frame in pair for key, other in frame.items() if key != name and credible(key))
        x,y = item["pixel"]
        r = RADII[name]
        confident = credible(name) and r <= x < 640-r and r <= y < 480-r
        item["status"] = "candidate" if stable and distinct and confident else "unconfirmed"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", type=Path, nargs="+")
    mode.add_argument("--review", type=Path, nargs=2)
    args = parser.parse_args()
    if args.train:
        np.savez_compressed(args.bank, **train(args.train))
    else:
        with np.load(args.bank, allow_pickle=False) as templates:
            print(json.dumps(review(*args.review, templates)))
