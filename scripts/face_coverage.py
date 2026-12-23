"""Какая часть лица попала в центральный фрагмент DeepFakeFace и как это влияет на ROC-AUC.

В ветви замены лица изменена только область лица. Если лицо не попало в центральный фрагмент
256×256, синтезированных пикселей в нём нет, и классы различаются только подготовкой
изображений. Поэтому ROC-AUC считается отдельно для фрагментов с лицом и без него.

Лица ищутся на исходных изображениях, до вырезания фрагмента. Детектор — YuNet из OpenCV Zoo
(face_detection_yunet_2023mar.onnx). Модели не переобучаются: используются предсказания,
которые собирает stats_report.

    python -m scripts.stats_report data=dm_only cv=holdout
    python -m scripts.face_coverage detect --model face_detection_yunet_2023mar.onnx
    python -m scripts.face_coverage compare

Группы фрагментов:
* face — внутри не менее половины рамки наибольшего лица;
* no_face — ни одна найденная рамка не пересекает фрагмент;
* no_face_strict — то же при пороге детектора 0,5 и при проверке самого фрагмента.
Изображения, где лицо не найдено или попало во фрагмент меньше чем наполовину, не сравниваются.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

SOURCES = ("wiki", "text2img", "inpainting", "insight")
SUBSETS = ("face", "no_face", "no_face_strict")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CROP = 256
THRESHOLD, LOW_THRESHOLD = 0.7, 0.5
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
RESULTS = Path(__file__).resolve().parents[1] / "results"

_detector = None


def match_originals(names: list[str], files: list[Path]) -> dict[int, Path]:
    """Исходное изображение для каждого фрагмента.

    normalize_domain называет фрагмент «номер в отсортированном списке»_«исходное имя»;
    сверяются обе части, чтобы другая версия набора не дала чужую разметку."""
    files = sorted(files)
    out = {}
    for name in names:
        index, stem = int(name[:6]), Path(name[7:]).stem
        if index >= len(files) or files[index].stem != stem:
            raise ValueError(f"Исходный файл не найден: {name}")
        out[index] = files[index]
    return out


def overlap(a, b) -> float:
    """Площадь пересечения рамок (x, y, ширина, высота)."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def crop_box(width: int, height: int) -> tuple[int, int, int, int]:
    return (width - CROP) // 2, (height - CROP) // 2, CROP, CROP


def coverage(face, width: int, height: int) -> float:
    """Доля рамки лица внутри центрального фрагмента."""
    return overlap(face, crop_box(width, height)) / (face[2] * face[3])


def find_faces(img: np.ndarray, detector) -> list[tuple[float, tuple]]:
    """Рамки лиц (оценка, рамка) на двух масштабах: крупные лица видны на уменьшенном кадре."""
    h, w = img.shape[:2]
    found = []
    for side in (640, 320):
        k = side / max(h, w)
        size = max(1, round(w * k)), max(1, round(h * k))
        interpolation = cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR
        scaled = cv2.resize(img, size, interpolation=interpolation) if k != 1 else img
        detector.setInputSize(size)
        faces = detector.detect(scaled)[1]
        for f in faces if faces is not None else ():
            sx, sy = w / size[0], h / size[1]
            x0, y0 = max(0.0, f[0] * sx), max(0.0, f[1] * sy)
            x1, y1 = min(w, (f[0] + f[2]) * sx), min(h, (f[1] + f[3]) * sy)
            if x1 - x0 >= 10 and y1 - y0 >= 10:
                box = tuple(float(v) for v in (x0, y0, x1 - x0, y1 - y0))
                found.append((float(f[-1]), box))
    keep: list[tuple[float, tuple]] = []
    for score, box in sorted(found, key=lambda t: -t[0]):
        area = box[2] * box[3]
        if all(
            (i := overlap(box, other)) / (area + other[2] * other[3] - i) < 0.3 for _, other in keep
        ):
            keep.append((score, box))
    return keep


def _init_detector(model: str) -> None:
    global _detector
    cv2.setNumThreads(1)
    _detector = cv2.FaceDetectorYN.create(model, "", (320, 320), LOW_THRESHOLD, 0.3, 5000)


def _detect_one(task: tuple[str, int, str]) -> dict:
    source, index, path = task
    img = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise OSError(f"Изображение не читается: {path}")
    h, w = img.shape[:2]
    low = find_faces(img, _detector)
    faces = [f for f in low if f[0] >= THRESHOLD]
    x, y, _, _ = crop_box(w, h)
    in_crop = find_faces(img[y : y + CROP, x : x + CROP].copy(), _detector)
    row = {"source": source, "index": index, "width": w, "height": h, "faces": len(faces)}
    if faces:
        score, box = max(faces, key=lambda f: f[1][2] * f[1][3])
        row["score"] = round(score, 3)
        row |= dict(zip(("x", "y", "face_width", "face_height"), (round(v, 1) for v in box)))
        row["coverage"] = round(coverage(box, w, h), 4)
        row["max_coverage"] = round(max(coverage(b, w, h) for _, b in faces), 4)
    outside = bool(faces) and all(coverage(b, w, h) == 0 for _, b in low)
    row["strict_outside"] = int(outside and not in_crop)
    return row


def detect(args: argparse.Namespace) -> None:
    if hashlib.sha256(Path(args.model).read_bytes()).hexdigest() != MODEL_SHA256:
        sys.exit("Файл модели отличается от face_detection_yunet_2023mar.onnx")
    paths = [Path(p) for p in pd.read_csv(args.split)["path"]]
    tasks = []
    for source in SOURCES:
        root = Path(args.images) / source
        files = [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS and p.is_file()]
        originals = match_originals([p.name for p in paths if p.parent.name == source], files)
        tasks += [(source, i, str(originals[i])) for i in sorted(originals)]
    with ProcessPoolExecutor(args.jobs, initializer=_init_detector, initargs=(args.model,)) as ex:
        table = pd.DataFrame(ex.map(_detect_one, tasks, chunksize=32))
    table.to_csv(args.table, index=False)
    print_shares(table)


def subsets(table: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "face": (table["coverage"] >= 0.5).to_numpy(),
        "no_face": (table["max_coverage"] == 0).to_numpy(),
        "no_face_strict": (table["strict_outside"] == 1).to_numpy(),
    }


def print_shares(table: pd.DataFrame) -> None:
    print("Доля изображений, %          реальные  синтезированные")
    real = table["source"] == "wiki"
    lines = {
        "лицо целиком (≥ 95 %)": table["coverage"] >= 0.95,
        "не менее половины лица": table["coverage"] >= 0.5,
        "лица вне фрагмента": table["max_coverage"] == 0,
        "лицо не найдено": table["faces"] == 0,
    }
    for name, mask in lines.items():
        print(f"{name:<28} {100 * mask[real].mean():8.1f} {100 * mask[~real].mean():16.1f}")


def rank(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Порядок по возрастанию оценки и начала групп совпадающих значений."""
    order = np.argsort(scores, kind="stable")
    return order, np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]


def weighted_auc(y: np.ndarray, ranked: tuple, weights: np.ndarray) -> float:
    """ROC-AUC с кратностями изображений — повтор бутстрэпа без новой сортировки."""
    order, starts = ranked
    pos = np.add.reduceat((weights * y)[order], starts)
    neg = np.add.reduceat((weights * (1 - y))[order], starts)
    return float((pos * (np.cumsum(neg) - neg / 2)).sum() / (pos.sum() * neg.sum()))


def resample(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Кратности изображений в повторной выборке, отдельно по классам."""
    weights = np.empty(len(y))
    for label in (1, 0):
        idx = np.flatnonzero(y == label)
        weights[idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)))
    return weights


def load_predictions(folder: Path, table: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """Оценки всех конфигураций основной матрицы в порядке строк таблицы разметки."""
    keys = list(zip(table["source"], table["index"]))
    names, scores = [], []
    for file in sorted(folder.glob("*.npz")):
        if "_r256" in file.stem:  # варианты с другим размером входа в матрицу 25 × 3 не входят
            continue
        with np.load(file, allow_pickle=False) as d:
            paths = [Path(str(p)) for p in d["path"]]
            score = {(p.parent.name, int(p.name[:6])): s for p, s in zip(paths, d["score"])}
        names.append(file.stem)
        scores.append([score[k] for k in keys])
    if not names:
        sys.exit(f"Предсказания не найдены: {folder}")
    return names, np.array(scores)


def compare_branch(job: tuple) -> tuple[list[dict], str]:
    branch, table, names, scores, repeats, seed = job
    in_branch = (table["source"].isin([branch, "wiki"]) | (branch == "all")).to_numpy()
    y_all = (table["source"] != "wiki").to_numpy().astype(int)
    rng = np.random.default_rng(seed)
    best = names.index("ml6_hybrid__xgboost") if "ml6_hybrid__xgboost" in names else 0
    rows, medians, text = [], {}, []
    data = {}
    for subset, mask in subsets(table).items():
        m = mask & in_branch
        y, ranked = y_all[m], [rank(s[m]) for s in scores]
        auc = [weighted_auc(y, r, np.ones(len(y))) for r in ranked]
        data[subset] = y, ranked
        medians[subset] = np.median(auc)
        for name, value in zip(names, auc):
            feature, classifier = name.split("__")
            rows.append(
                {
                    "branch": branch,
                    "subset": subset,
                    "feature": feature,
                    "classifier": classifier,
                    "n_synthetic": int(y.sum()),
                    "n_real": int((1 - y).sum()),
                    "roc_auc": round(value, 6),
                }
            )
        text.append(
            f"{branch:<11} {subset:<15} {int(y.sum()):5d} / {int((1 - y).sum()):<5d} "
            f"медиана {medians[subset]:.4f}   {names[best]} {auc[best]:.4f}"
        )
    if repeats:
        diff, strict = [], []
        for _ in range(repeats):
            pair = []
            for subset in ("face", "no_face"):
                y, ranked = data[subset]
                w = resample(y, rng)
                pair.append(np.median([weighted_auc(y, r, w) for r in ranked]))
            diff.append(pair[0] - pair[1])
        y, ranked = data["no_face_strict"]
        for _ in range(repeats):
            strict.append(weighted_auc(y, ranked[best], resample(y, rng)))
        lo, hi = np.quantile(diff, [0.025, 0.975])
        delta = medians["face"] - medians["no_face"]
        text.append(
            f"{'':<11} разность медиан face − no_face {delta:.3f} (95 % ДИ {lo:.3f}–{hi:.3f})"
        )
        lo, hi = np.quantile(strict, [0.025, 0.975])
        text.append(f"{'':<11} {names[best]}, no_face_strict: 95 % ДИ {lo:.4f}–{hi:.4f}")
    return rows, "\n".join(text)


def compare(args: argparse.Namespace) -> None:
    table = pd.read_csv(args.table)
    print_shares(table)
    names, scores = load_predictions(Path(args.predictions), table)
    print(f"\nКонфигураций: {len(names)}. Изображения: синтезированные / реальные")
    jobs = [(b, table, names, scores, args.bootstrap, args.seed) for b in (*SOURCES[1:], "all")]
    rows = []
    with ProcessPoolExecutor(min(args.jobs, len(jobs))) as ex:
        for part, text in ex.map(compare_branch, jobs):
            rows += part
            print(text)
    pd.DataFrame(rows).to_csv(args.out, index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    jobs = int(os.environ.get("DEEPFAKES_N_JOBS", "8"))

    p = sub.add_parser("detect", help="найти лица на исходных изображениях тестовой части")
    p.add_argument("--model", required=True, help="файл face_detection_yunet_2023mar.onnx")
    p.add_argument("--images", default="data/raw/dff_extracted", help="распакованный DeepFakeFace")
    p.add_argument("--split", default="data/splits/dm_only/v3/test.csv")
    p.add_argument("--table", default=str(RESULTS / "face-coverage.csv"))
    p.add_argument("--jobs", type=int, default=jobs)
    p.set_defaults(func=detect)

    p = sub.add_parser("compare", help="ROC-AUC на фрагментах с лицом и без него")
    p.add_argument("--table", default=str(RESULTS / "face-coverage.csv"))
    p.add_argument("--predictions", default="reports/predictions/dm_only_v3_holdout")
    p.add_argument("--out", default=str(RESULTS / "face-subsets.csv"))
    p.add_argument("--bootstrap", type=int, default=5000, help="число повторов, 0 — без интервалов")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--jobs", type=int, default=jobs)
    p.set_defaults(func=compare)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
