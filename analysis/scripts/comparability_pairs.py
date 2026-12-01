#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute pairwise ordering agreement at the reported AUC-E resolutions."""
import argparse
import itertools
import json
import os

AUC_E_MAX = 2.0 / 3.0


def load(root):
    p = os.path.join(root, "analysis/results/"
                           "metric_confound/metric_confound.json")
    d = json.load(open(p, encoding="utf-8"))
    rows = {}
    for k, v in d["models"].items():
        a, nd = v["auc_all"], v["auc_nondegen"]
        w_from_rate = v.get("degen_rate")
        disp = a - nd
        # 自检:w 由恒等式反算,应与退化题占比一致
        w_id = disp / (AUC_E_MAX - nd) if (AUC_E_MAX - nd) else 0.0
        rows[k] = {
            "display": v.get("display", k),
            "auc_e": a,
            "auc_e_nondegen": nd,
            "displacement": disp,
            "w_identity": w_id,
            "w_degen_rate": w_from_rate,
            "w_residual": (w_id - w_from_rate) if w_from_rate is not None else None,
        }
    return p, rows


def pairs_at(rows, keys, resolution):
    """返回 (可判定对数, 倒转数, 倒转清单)。"""
    n_pairs = 0
    inversions = []
    for a, b in itertools.combinations(sorted(keys), 2):
        ra, rb = rows[a], rows[b]
        if abs(ra["auc_e"] - rb["auc_e"]) <= resolution:
            continue           # 差距在分辨率内,不判定
        n_pairs += 1
        raw_order = ra["auc_e"] > rb["auc_e"]
        nd_order = ra["auc_e_nondegen"] > rb["auc_e_nondegen"]
        if raw_order != nd_order:
            inversions.append({
                "a": a, "b": b,
                "auc_e": [ra["auc_e"], rb["auc_e"]],
                "auc_e_nondegen": [ra["auc_e_nondegen"], rb["auc_e_nondegen"]],
            })
    return n_pairs, len(inversions), inversions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src, rows = load(a.root)
    os.makedirs(a.out, exist_ok=True)

    resid = max(abs(r["w_residual"]) for r in rows.values()
                if r["w_residual"] is not None)
    print("载入 %d 个模型,来源 %s" % (len(rows), src))
    print("恒等式自检:w 由位移反算 vs 退化题占比,最大残差 %.2e" % resid)

    print("\n逐模型位移(= AUC-E - AUC-E_nd):")
    for k, r in sorted(rows.items(), key=lambda kv: kv[1]["displacement"]):
        print("  %-26s AUC-E %.4f  去退化 %.4f  位移 %.4f  w %.3f"
              % (r["display"], r["auc_e"], r["auc_e_nondegen"],
                 r["displacement"], r["w_identity"]))

    report = {
        "source": os.path.relpath(src, a.root),
        "auc_e_max": AUC_E_MAX,
        "n_models": len(rows),
        "identity_max_residual_on_w": resid,
        "models": rows,
        "bands": {},
    }
    for thr, res in ((0.032, 0.015), (0.020, 0.005)):
        keys = [k for k, r in rows.items() if r["displacement"] <= thr]
        np_, ninv, inv = pairs_at(rows, keys, res)
        report["bands"]["disp<=%.3f@res%.3f" % (thr, res)] = {
            "displacement_threshold": thr,
            "resolution": res,
            "n_models": len(keys),
            "models": sorted(keys),
            "n_decidable_pairs": np_,
            "n_inversions": ninv,
            "inversions": inv,
            "excluded_models": sorted(k for k in rows if k not in keys),
        }
        print("\n位移 <= %.3f:%d / %d 个模型" % (thr, len(keys), len(rows)))
        print("  排除:%s" % (", ".join(rows[k]["display"]
                                      for k in rows if k not in keys) or "无"))
        print("  分辨率 %.3f 下可判定 %d 对,倒转 %d 次" % (res, np_, ninv))
        for d in inv:
            print("    倒转 %s vs %s" % (rows[d["a"]]["display"], rows[d["b"]]["display"]))

    out = os.path.join(a.out, "comparability.json")
    json.dump(report, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("\n写入 %s" % out)


if __name__ == "__main__":
    main()
