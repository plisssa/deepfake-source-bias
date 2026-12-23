"""Доверительные интервалы медианной ROC-AUC и значимость различий между группами признаков.

Медиана по 75 конфигурациям и медианы семи групп признаков пересчитываются на повторных выборках
тестовой части (бутстрэп отдельно по классам). Парные различия групп проверяются с поправкой Холма
на 21 сравнение в каждом условии. Для режимов Stable Diffusion расчёт повторяется с выборкой
исходных кадров: реальное изображение входит в повторную выборку вместе со своей синтезированной
версией. Модели не переобучаются, поэтому разброс между повторными запусками не учитывается.

Нужны предсказания, которые собирает stats_report. Для каждого условия:

    python -m scripts.stats_report data=pairs_vae cv=holdout
    python -m scripts.group_stats

Таблицы: results/group-medians.csv (строка `all` — все 75 конфигураций) и
results/group-differences.csv.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from deepfakes.eval.stats import holm

RESULTS = Path(__file__).resolve().parents[1] / "results"
FOLDERS = {
    "A": "celeba_vs_140k_v2_holdout",
    "C": "ctrl_resample_v1_holdout",
    "D": "gan_only_v1_holdout",
    "F-test": "dm_only_v3_holdout",
    "G-vae": "pairs_vae_v2_holdout",
    "G-img2img": "pairs_img2img_v2_holdout",
    "G-inpaint": "pairs_inpaint_v2_holdout",
    "G-stylegan": "pairs_stylegan_v2_holdout",
}
PAIRED = ("G-vae", "G-img2img", "G-inpaint")
PREFIXES = {
    "col": "color",
    "freq": "spectral",
    "grad": "gradient",
    "tex": "texture",
    "noise": "noise",
    "ela": "ela",
    "ml": "combined",
    "rob": "combined",
}
GROUPS = tuple(dict.fromkeys(PREFIXES.values()))
CHUNK = 250  # повторов за один проход


def group_of(feature: str) -> str:
    return PREFIXES[feature.split("_")[0].rstrip("0123456789")]


def load(folder: Path, configs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Пути, метки и оценки всех конфигураций (строки — конфигурации) в общем порядке изображений."""
    paths = labels = None
    scores = []
    for row in configs.itertuples():
        file = folder / f"{row.feature}__{row.classifier}.npz"
        if not file.exists():
            sys.exit(f"Предсказания не найдены: {file}")
        with np.load(file, allow_pickle=False) as d:
            order = np.argsort(d["path"])
            p, y, s = d["path"][order], d["y"][order].astype(int), d["score"][order]
        if paths is None:
            paths, labels = p, y
        elif not (np.array_equal(p, paths) and np.array_equal(y, labels)):
            sys.exit(f"Состав тестовой части отличается от других конфигураций: {file}")
        scores.append(s)
    return paths, labels, np.array(scores)


def draw(y: np.ndarray, frames: np.ndarray | None, repeats: int, rng) -> np.ndarray:
    """Кратности изображений в повторных выборках: по классам либо по исходным кадрам."""
    if frames is not None:
        n = frames.max() + 1
        return rng.multinomial(n, np.full(n, 1 / n), size=repeats)[:, frames].astype(float)
    weights = np.zeros((repeats, len(y)))
    for label in (1, 0):
        idx = np.flatnonzero(y == label)
        weights[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=repeats)
    return weights


def weighted_aucs(y: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """ROC-AUC для каждой строки кратностей; совпадающие оценки получают половину веса."""
    order = np.argsort(scores, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    w, positive = weights[:, order], y[order] == 1
    pos = np.add.reduceat(w * positive, starts, axis=1)
    neg = np.add.reduceat(w * ~positive, starts, axis=1)
    wins = (pos * (np.cumsum(neg, axis=1) - neg / 2)).sum(axis=1)
    return wins / (pos.sum(axis=1) * neg.sum(axis=1))


def replicate(job: tuple) -> np.ndarray:
    """Повторы × конфигурации. Одно начальное значение даёт всем конфигурациям одни и те же выборки."""
    y, scores, frames, repeats, seed = job
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, repeats, CHUNK):
        weights = draw(y, frames, min(CHUNK, repeats - start), rng)
        out.append(np.stack([weighted_aucs(y, s, weights) for s in scores], axis=1))
    return np.vstack(out)


def two_sided_p(diff: np.ndarray) -> float:
    """Доля повторов, где разность меняет знак, — двусторонняя оценка с поправкой на единицу."""
    tail = min((diff <= 0).sum(), (diff >= 0).sum())
    return min(1.0, 2 * (1 + tail) / (len(diff) + 1))


def group_medians(auc: np.ndarray, groups: np.ndarray) -> dict[str, np.ndarray]:
    return {g: np.median(auc[..., groups == g], axis=-1) for g in GROUPS}


def summarize(auc: np.ndarray, reps: np.ndarray, groups: np.ndarray) -> tuple[list, list]:
    base, boot = group_medians(auc, groups), group_medians(reps, groups)
    medians = []
    for name, value, sample in [
        ("all", np.median(auc), np.median(reps, axis=1)),
        *((g, base[g], boot[g]) for g in GROUPS),
    ]:
        lo, hi = np.percentile(sample, [2.5, 97.5])
        n = len(groups) if name == "all" else int((groups == name).sum())
        medians.append({"group": name, "configs": n, "median": value, "ci_low": lo, "ci_high": hi})
    order = sorted(GROUPS, key=lambda g: -base[g])
    differences = []
    for a, b in itertools.combinations(order, 2):
        diff = boot[a] - boot[b]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        differences.append(
            {
                "group_a": a,
                "group_b": b,
                "difference": base[a] - base[b],
                "ci_low": lo,
                "ci_high": hi,
                "p": two_sided_p(diff),
            }
        )
    for row, p in zip(differences, holm([d.pop("p") for d in differences])):
        row["p_holm"] = p
    return medians, differences


def sign_changes(auc: np.ndarray, features: np.ndarray, a: str, b: str) -> list[str]:
    """Семейства, без которых разность медиан групп a и b меняет знак."""
    groups = np.array([group_of(f) for f in features])

    def difference(keep: np.ndarray) -> float:
        return np.median(auc[keep & (groups == a)]) - np.median(auc[keep & (groups == b)])

    sign = np.sign(difference(np.ones(len(auc), bool)))
    return [f for f in sorted(set(features)) if np.sign(difference(features != f)) != sign]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--predictions", default="reports/predictions")
    ap.add_argument("--conditions", nargs="+", choices=FOLDERS, default=list(FOLDERS))
    ap.add_argument("--out", default=str(RESULTS), help="каталог для двух таблиц")
    ap.add_argument("--bootstrap", type=int, default=5000, help="число повторов")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("DEEPFAKES_N_JOBS", "8")))
    args = ap.parse_args()

    benchmark = pd.read_csv(RESULTS / "feature-benchmark.csv")
    runs, jobs, blocks = [], [], []
    for condition in args.conditions:
        configs = benchmark[benchmark["condition"] == condition]
        paths, y, scores = load(Path(args.predictions) / FOLDERS[condition], configs)
        auc = np.array([weighted_aucs(y, s, np.ones((1, len(y))))[0] for s in scores])
        if np.abs(auc - configs["roc_auc"].to_numpy()).max() > 1e-4:
            sys.exit(f"{condition}: ROC-AUC не совпадает с results/feature-benchmark.csv")
        features = configs["feature"].to_numpy()
        for resampling in ("class", "frame") if condition in PAIRED else ("class",):
            frames = None
            if resampling == "frame":
                _, frames = np.unique([Path(str(p)).stem for p in paths], return_inverse=True)
                if not (np.bincount(frames) == 2).all():
                    sys.exit(f"{condition}: у исходного кадра нет пары")
            runs.append((condition, resampling, y, auc, features))
            parts = np.array_split(np.arange(len(scores)), 5)
            blocks.append(len(parts))
            jobs += [(y, scores[i], frames, args.bootstrap, args.seed) for i in parts]

    with ProcessPoolExecutor(args.jobs) as ex:
        done = ex.map(replicate, jobs)
        medians, differences = [], []
        for (condition, resampling, y, auc, features), n in zip(runs, blocks):
            reps = np.hstack(list(itertools.islice(done, n)))
            groups = np.array([group_of(f) for f in features])
            head = {"condition": condition, "resampling": resampling}
            size = {"n_synthetic": int(y.sum()), "n_real": int((1 - y).sum())}
            med, dif = summarize(auc, reps, groups)
            medians += [head | m | size for m in med]
            differences += [head | d for d in dif]
            total, significant = med[0], sum(d["p_holm"] < 0.05 for d in dif)
            print(
                f"{condition:<11}{resampling:<6} медиана {total['median']:.4f} "
                f"(95 % ДИ {total['ci_low']:.4f}–{total['ci_high']:.4f}), "
                f"значимых различий групп {significant} из {len(dif)}"
            )
            if resampling == "class" and condition.startswith("G"):
                changed = sign_changes(auc, features, "spectral", "color")
                print(f"{'':<17} знак spectral − color меняется без: {changed or 'никаких'}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(medians).round(6).to_csv(out / "group-medians.csv", index=False)
    pd.DataFrame(differences).round(6).to_csv(out / "group-differences.csv", index=False)


if __name__ == "__main__":
    main()
