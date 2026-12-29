#!/usr/bin/env python3
"""Does the surprise score separate possible from impossible videos?

Reads one output folder written by scripts/score/score_benchmark.sh (segments/, labels/) and
prints a report with controls, so a result can be told apart from a pipeline artifact:

  1. Clip-level AUC (impossible scored above possible) for several per-clip summaries.
  2. Scene-matched comparison: each scene holds clips that are identical up to the event, so
     only pairs from the same scene are compared (bootstrap CI over scenes, sign test).
  3. Null control: possible-vs-possible (and impossible-vs-impossible) pairs from the same
     scene. If impossible-vs-possible differences are no bigger than these, there is no signal.
  4. Time-aligned curves: mean (impossible - possible) surprise per window position. A real
     signal is ~0 before the event and rises after it.
  5. Motion confound: correlation of surprise with copy_error (the "nothing changes" baseline).

Usage:  python3 scripts/analysis/analyze_benchmark.py runs_results/<run>   (standard library only)
"""
import csv
import glob
import json
import math
import os
import random
import sys
from itertools import combinations
from statistics import mean, pstdev


def load(out_dir):
    labels, segs = {}, {}
    for f in glob.glob(f"{out_dir}/labels/*.status.json"):
        name = os.path.basename(f)[: -len(".status.json")]
        labels[name] = bool(json.load(open(f))["header"]["is_possible"])
    for f in glob.glob(f"{out_dir}/segments/*_segments.csv"):
        name = os.path.basename(f)[: -len("_segments.csv")]
        rows = sorted(csv.DictReader(open(f)), key=lambda r: float(r["start_sec"]))
        segs[name] = [(float(r["start_sec"]), float(r["end_sec"]), float(r["surprise"]),
                       float(r["copy_error"])) for r in rows]
    names = sorted(n for n in segs if n in labels)
    return names, labels, segs


def auc(pos_scores, neg_scores):
    """P(random impossible score > random possible score); ties count half."""
    if not pos_scores or not neg_scores:
        return float("nan")
    w = sum((i > p) + 0.5 * (i == p) for i in neg_scores for p in pos_scores)
    return w / (len(pos_scores) * len(neg_scores))


def pearson(x, y):
    mx, my = mean(x), mean(y)
    sx, sy = pstdev(x), pstdev(y)
    return float("nan") if sx == 0 or sy == 0 else mean((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def binom_two_sided(k, n):
    """Exact two-sided sign test p-value against p=0.5."""
    if n == 0:
        return float("nan")
    tail = sum(math.comb(n, i) for i in range(max(k, n - k), n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main(out_dir):
    names, labels, segs = load(out_dir)
    scene = lambda n: n.rsplit("_", 1)[0]
    n_pos = sum(labels[n] for n in names)
    print(f"== {out_dir}\nclips: {len(names)}  (possible {n_pos}, impossible {len(names) - n_pos})")

    # ---- sanity of the windowing (catches wrong-fps problems) --------------------------------
    counts = sorted({len(segs[n]) for n in names})
    starts = [s[0] for s in segs[names[0]]]
    steps = sorted({round(b - a, 3) for a, b in zip(starts, starts[1:])})
    print(f"windows per clip: {counts}   window start step(s): {steps} s   "
          f"window length: {segs[names[0]][0][1] - segs[names[0]][0][0]:.2f} s")
    print(f"first clip window starts: {starts}")

    # ---- per-clip summaries ------------------------------------------------------------------
    summ = {
        "mean over windows": lambda n: mean(s[2] for s in segs[n]),
        "max over windows": lambda n: max(s[2] for s in segs[n]),
        "max minus first window": lambda n: max(s[2] for s in segs[n]) - segs[n][0][2],
        "motion proxy (copy_error), mean": lambda n: mean(s[3] for s in segs[n]),
    }
    scenes = {}
    for n in names:
        scenes.setdefault(scene(n), []).append(n)

    print("\n1) Clip-level AUC (0.5 = chance) and scene-matched AUC")
    print(f"{'summary':34s} {'AUC':>6s} {'scene-AUC':>10s} {'95% CI (scenes)':>18s} {'scenes +/-':>11s} {'sign p':>7s}")
    rng = random.Random(0)
    for label, fn in summ.items():
        val = {n: fn(n) for n in names}
        a_all = auc([val[n] for n in names if labels[n]], [val[n] for n in names if not labels[n]])

        def scene_auc(keys):
            w = t = 0.0
            for k in keys:
                P = [val[n] for n in scenes[k] if labels[n]]
                I = [val[n] for n in scenes[k] if not labels[n]]
                w += sum((i > p) + 0.5 * (i == p) for i in I for p in P)
                t += len(I) * len(P)
            return w / t if t else float("nan")

        keys = sorted(scenes)
        a_scene = scene_auc(keys)
        boots = sorted(scene_auc([rng.choice(keys) for _ in keys]) for _ in range(2000))
        lo, hi = boots[50], boots[1949]
        diffs = [mean(val[n] for n in scenes[k] if not labels[n]) - mean(val[n] for n in scenes[k] if labels[n])
                 for k in keys if any(labels[n] for n in scenes[k]) and any(not labels[n] for n in scenes[k])]
        up = sum(d > 0 for d in diffs)
        print(f"{label:34s} {a_all:6.3f} {a_scene:10.3f} {f'[{lo:.3f}, {hi:.3f}]':>18s} "
              f"{f'{up}/{len(diffs)}':>11s} {binom_two_sided(up, len(diffs)):7.3f}")

    # ---- null control: same-label pairs within a scene ---------------------------------------
    print("\n2) Null control: |difference of clip mean surprise| for pairs from the same scene")
    mv = {n: mean(s[2] for s in segs[n]) for n in names}
    groups = {"impossible vs possible": [], "possible vs possible": [], "impossible vs impossible": []}
    for k, ns in scenes.items():
        for a, b in combinations(ns, 2):
            key = ("impossible vs possible" if labels[a] != labels[b]
                   else "possible vs possible" if labels[a] else "impossible vs impossible")
            groups[key].append(abs(mv[a] - mv[b]))
    for k, v in groups.items():
        print(f"  {k:26s} n={len(v):3d}  mean |diff| = {mean(v):.5f}" if v else f"  {k}: none")
    if groups["impossible vs possible"] and groups["possible vs possible"]:
        r = mean(groups["impossible vs possible"]) / mean(groups["possible vs possible"])
        print(f"  ratio (impossible-vs-possible / possible-vs-possible) = {r:.2f}   (~1 means no signal)")

    # ---- time-aligned curves ------------------------------------------------------------------
    print("\n3) Mean surprise difference per window start, averaged over scenes")
    print("   impossible-possible should rise after the event; possible-possible is the null (~0)")
    n_w = min(len(segs[n]) for n in names)
    ip = [[] for _ in range(n_w)]
    pp = [[] for _ in range(n_w)]
    for k, ns in scenes.items():
        I = [n for n in ns if not labels[n]]
        P = [n for n in ns if labels[n]]
        for w in range(n_w):
            if I and P:
                ip[w].append(mean(segs[i][w][2] for i in I) - mean(segs[p][w][2] for p in P))
            if len(P) >= 2:
                pp[w].append(segs[P[0]][w][2] - segs[P[1]][w][2])
    print(f"   {'start':>6s} {'imp - pos':>10s} {'+/- se':>8s} {'pos - pos':>10s} {'+/- se':>8s}")
    for w in range(n_w):
        se = lambda v: pstdev(v) / math.sqrt(len(v)) if len(v) > 1 else float("nan")
        print(f"   {segs[names[0]][w][0]:6.2f} {mean(ip[w]):+10.5f} {se(ip[w]):8.5f} "
              f"{(mean(pp[w]) if pp[w] else float('nan')):+10.5f} {se(pp[w]):8.5f}")

    # ---- motion confound ------------------------------------------------------------------------
    s_all = [s[2] for n in names for s in segs[n]]
    c_all = [s[3] for n in names for s in segs[n]]
    print(f"\n4) Motion confound: corr(surprise, copy_error) over all {len(s_all)} windows = {pearson(s_all, c_all):+.3f}")
    print("   (near +1: the score mostly tracks how much changes, not whether it is physically plausible)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1].rstrip("/"))
