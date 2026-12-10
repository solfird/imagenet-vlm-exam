"""Every number of the post, from the result files. Nothing in the text is typed by hand.

Usage: post_numbers.py RESULTS_DIR DATA_DIR    (DATA_DIR holds real.json and classnames.json)
Writes RESULTS_DIR/numbers.json and prints a report. Analysis as fixed in PROTOCOL.md section 6,
with the 2026-12-09 amendment (bootstrap intervals kept; McNemar, Holm and the rerun rule dropped).
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import numpy as np
from numbers_lib import answer_of, bootstrap, real_correct, val_index

CNNS = {  # file stem: (display name, year of the architecture, era of the challenge?)
    "inception_v3": ("Inception-v3", 2015, True),
    "resnet152": ("ResNet-152", 2015, True),
    "resnext101_32x8d": ("ResNeXt-101 32x8d", 2016, True),
    "senet154": ("SENet-154", 2017, False),
    "convnextv2_huge_512": ("ConvNeXt V2 Huge", 2023, False),
    "eva02_large_448": ("EVA-02 Large", 2023, False),
}
VLMS = {
    "gemma-4-31B-it": "Gemma 4 31B",
    "Qwen4-35B-A3B-FP8": "Qwen4-35B-A3B",
    "Inkling-2-Mini": "Inkling-2-Mini",
}
DOGS = range(151, 269)  # the 118 dog classes, Chihuahua to Mexican hairless dog
SEED = 20161209


def ci(samples: np.ndarray) -> list[float]:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return [round(100 * float(lo), 2), round(100 * float(hi), 2)]


def pct(x: float) -> float:
    return round(100 * float(x), 2)


def main(results: Path, data: Path) -> dict:
    real = json.loads((data / "real.json").read_text())
    names = json.loads((data / "classnames.json").read_text())
    stems = list(CNNS) + list(VLMS)
    rows = {s: [json.loads(line) for line in (results / f"{s}.jsonl").read_text().splitlines()] for s in stems}

    # Same images, same order, for every model.
    order = {s: {r["path"]: r for r in rows[s]} for s in stems}
    a_paths = sorted(p for p, r in order[stems[0]].items() if r["set"] == "testA")
    c_paths = sorted(p for p, r in order[stems[0]].items() if r["set"] == "testC")
    for s in stems:
        assert sorted(p for p, r in order[s].items() if r["set"] == "testA") == a_paths, s
        assert sorted(p for p, r in order[s].items() if r["set"] == "testC") == c_paths, s
    assert len(a_paths) == 49_500 and len(c_paths) == 10_000

    label_a = np.array([order[stems[0]][p]["label"] for p in a_paths])
    label_c = np.array([order[stems[0]][p]["label"] for p in c_paths])
    ans_a = np.array([[answer_of(order[s][p]) for p in a_paths] for s in stems])
    ans_c = np.array([[answer_of(order[s][p]) for p in c_paths] for s in stems])
    for s in stems:  # labels agree across files
        assert [order[s][p]["label"] for p in a_paths] == label_a.tolist(), s

    real_sets = [real[val_index(p)] for p in a_paths]
    has_real = np.array([bool(x) for x in real_sets])
    ok_a = (ans_a == label_a).astype(np.float64)
    ok_c = (ans_c == label_c).astype(np.float64)
    ok_real = np.array([[bool(real_correct(int(a), rs)) if rs else False for a, rs in zip(ans_a[i], real_sets)]
                        for i in range(len(stems))], dtype=np.float64)[:, has_real]
    ok_a_on_real = ok_a[:, has_real]

    # One set of resamples per image set, shared by all models: paired differences come out of the same draws.
    boot_a = bootstrap(ok_a, seed=SEED)
    boot_c = bootstrap(ok_c, seed=SEED + 1)
    boot_r = bootstrap(np.vstack([ok_a_on_real, ok_real]), seed=SEED + 2)
    k = len(stems)

    out: dict = {"n": {"testA": len(a_paths), "testC": len(c_paths), "testA_with_real": int(has_real.sum()),
                       "resamples": boot_a.shape[0], "seed": SEED}, "models": {}}
    for i, s in enumerate(stems):
        m = {
            "name": CNNS[s][0] if s in CNNS else VLMS[s],
            "kind": "cnn" if s in CNNS else "vlm",
            "top1_original": pct(ok_a[i].mean()), "top1_original_ci": ci(boot_a[:, i]),
            "top1_original_on_real_subset": pct(ok_a_on_real[i].mean()),
            "top1_real": pct(ok_real[i].mean()), "top1_real_ci": ci(boot_r[:, k + i]),
            "top1_v2": pct(ok_c[i].mean()), "top1_v2_ci": ci(boot_c[:, i]),
            "drop_v2": pct(ok_a[i].mean() - ok_c[i].mean()), "drop_v2_ci": ci(boot_a[:, i] - boot_c[:, i]),
        }
        dog = np.isin(label_a, list(DOGS))
        m["top1_dogs"] = pct(ok_a[i][dog].mean())
        m["top1_not_dogs"] = pct(ok_a[i][~dog].mean())
        err = ok_a[i] == 0
        m["share_of_errors_on_dog_images"] = pct((err & dog).sum() / err.sum())
        wrong_orig = ok_a_on_real[i] == 0
        m["share_of_original_errors_right_on_real"] = pct((wrong_orig & (ok_real[i] == 1)).sum() / wrong_orig.sum())
        if s in CNNS:
            m["year"] = CNNS[s][1]
            top5 = np.array([label_a[j] in order[s][p]["top5"] for j, p in enumerate(a_paths)])
            m["top5_error_original"] = pct(1 - top5.mean())
        else:
            m["no_answer_testA"] = pct((ans_a[i] == -1).mean())
            m["no_answer_v2"] = pct((ans_c[i] == -1).mean())
            if "finish" in rows[s][0]:
                fin_a = [order[s][p]["finish"] for p in a_paths]
                fin_c = [order[s][p]["finish"] for p in c_paths]
                toks = [r["out_tokens"] for r in rows[s] if r["set"] != "design"]
                m["cut_off_testA"] = pct(fin_a.count("length") / len(fin_a))
                m["cut_off_v2"] = pct(fin_c.count("length") / len(fin_c))
                m["median_output_tokens"] = statistics.median(toks)
                answered = ans_a[i] != -1
                m["top1_original_when_answered"] = pct(ok_a[i][answered].mean())
        out["models"][s] = m

    # Headline: best VLM against the best CNN of the 2015-2016 challenges, same images, paired.
    era = [s for s in CNNS if CNNS[s][2]]
    best_cnn = max(era, key=lambda s: out["models"][s]["top1_original"])
    best_vlm = max(VLMS, key=lambda s: out["models"][s]["top1_original"])
    out["headline"] = {"best_cnn_2015_2016": best_cnn, "best_vlm": best_vlm, "pairs": {}}
    ic = stems.index(best_cnn)
    for v in VLMS:
        iv = stems.index(v)
        d_orig = boot_a[:, iv] - boot_a[:, ic]
        d_real_orig = boot_r[:, iv] - boot_r[:, ic]            # original labels, ReaL subset
        d_real = boot_r[:, k + iv] - boot_r[:, k + ic]          # ReaL labels, same subset
        out["headline"]["pairs"][v] = {
            "diff_original": pct(ok_a[iv].mean() - ok_a[ic].mean()), "diff_original_ci": ci(d_orig),
            "diff_original_on_real_subset": pct(ok_a_on_real[iv].mean() - ok_a_on_real[ic].mean()),
            "diff_real": pct(ok_real[iv].mean() - ok_real[ic].mean()), "diff_real_ci": ci(d_real),
            "gap_change_on_real": pct((ok_real[iv].mean() - ok_real[ic].mean())
                                      - (ok_a_on_real[iv].mean() - ok_a_on_real[ic].mean())),
            "gap_change_on_real_ci": ci(d_real - d_real_orig),
        }

    # Dogs' share of the headline gap: errors the best VLM makes on dog images beyond the best CNN's.
    iv, ic = stems.index(best_vlm), stems.index(best_cnn)
    dog = np.isin(label_a, list(DOGS))
    gap_images = ok_a[ic].sum() - ok_a[iv].sum()
    dog_gap = ok_a[ic][dog].sum() - ok_a[iv][dog].sum()
    out["headline"]["gap_images"] = int(gap_images)
    out["headline"]["gap_images_on_dogs"] = int(dog_gap)
    out["headline"]["share_of_gap_on_dogs"] = pct(dog_gap / gap_images)
    out["headline"]["diff_not_dogs"] = pct(ok_a[iv][~dog].mean() - ok_a[ic][~dog].mean())

    # Inkling on the images it answered, against the others on the same images and on the ones it did not.
    ik = stems.index("Inkling-2-Mini")
    answered = ans_a[ik] != -1
    out["inkling_subsets"] = {"answered": int(answered.sum()), "unanswered": int((~answered).sum())}
    for s in stems:
        i = stems.index(s)
        out["inkling_subsets"][s] = {"top1_on_answered": pct(ok_a[i][answered].mean()),
                                     "top1_on_unanswered": pct(ok_a[i][~answered].mean())}

    # ImageNetV2 against test A on the six classifiers: a line, and the drop it predicts at each VLM's level.
    xa = np.array([out["models"][c]["top1_original"] for c in CNNS])
    xc = np.array([out["models"][c]["top1_v2"] for c in CNNS])
    slope, icept = np.polyfit(xa, xc, 1)
    out["v2_trend"] = {"slope": round(float(slope), 3), "intercept": round(float(icept), 2), "predicted_drop": {}}
    for v in VLMS:
        a = out["models"][v]["top1_original"]
        out["v2_trend"]["predicted_drop"][v] = round(float(a - (slope * a + icept)), 2)

    # "Who is right" pool: best VLM wrong on the original label, right on ReaL. Drawn, not picked.
    iv = stems.index(best_vlm)
    sub = [p for p, h in zip(a_paths, has_real) if h]
    pool = [j for j in range(len(sub)) if ok_a_on_real[iv][j] == 0 and ok_real[iv][j] == 1]
    pick = np.random.default_rng(SEED).choice(len(pool), size=8, replace=False)
    out["examples"] = []
    for j in sorted(pool[t] for t in pick):
        p = sub[j]
        r = order[best_vlm][p]
        out["examples"].append({"path": p, "original": names[r["label"]], "answer": r["answer"],
                                "real": [names[x] for x in real[val_index(p)]],
                                "best_cnn": names[answer_of(order[best_cnn][p])]})
    out["examples_pool_size"] = len(pool)

    (results / "numbers.json").write_text(json.dumps(out, indent=1))
    return out


def report(out: dict) -> None:
    n = out["n"]
    print(f"test A {n['testA']}, with ReaL {n['testA_with_real']}, ImageNetV2 {n['testC']}, "
          f"{n['resamples']} resamples, seed {n['seed']}")
    print(f"{'model':20} {'orig':>6} {'95% CI':>15} {'ReaL':>6} {'V2':>6} {'drop':>6} "
          f"{'dogs':>6} {'other':>6} {'err->ReaL ok':>12}")
    for m in out["models"].values():
        print(f"{m['name']:20} {m['top1_original']:6.2f} {m['top1_original_ci']!s:>15} {m['top1_real']:6.2f} "
              f"{m['top1_v2']:6.2f} {m['drop_v2']:6.2f} {m['top1_dogs']:6.2f} {m['top1_not_dogs']:6.2f} "
              f"{m['share_of_original_errors_right_on_real']:12.2f}")
    for m in out["models"].values():
        extra = {k: v for k, v in m.items() if k.startswith(("top5", "no_answer", "cut_off", "median", "when"))
                 or k == "top1_original_when_answered"}
        if extra:
            print(m["name"], extra)
    h = out["headline"]
    print("best 2015-2016 CNN:", h["best_cnn_2015_2016"], "| best VLM:", h["best_vlm"])
    for v, d in h["pairs"].items():
        print(v, d)
    print("examples pool", out["examples_pool_size"])
    for e in out["examples"]:
        print(" ", e)


if __name__ == "__main__":
    report(main(Path(sys.argv[1]), Path(sys.argv[2])))
