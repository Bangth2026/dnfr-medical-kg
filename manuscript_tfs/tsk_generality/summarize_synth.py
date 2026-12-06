import json, numpy as np
import sys
FN = sys.argv[1] if len(sys.argv) > 1 else "synth"
R = json.load(open(f"./{FN}.json"))
PROD = 1.0 if (len(sys.argv) > 2 and sys.argv[2] == "hamacher") else 0.0
out = {}
for pt in sorted({r["p_true"] for r in R}):
    rs = [r for r in R if r["p_true"] == pt]
    for reg in ["oracle", "learned"]:
        within, contains, excl_prod, rng, resolved, lp, argmin = [], [], [], [], [], {}, []
        for r in rs:
            o = r[reg]; thr = r["threshold"]
            g = [float(k) for k in o["profile"]]; L = np.array([v["train_loss"] for v in o["profile"].values()])
            gaps = np.array([v["chain_gap"] for v in o["profile"].values()])
            w = [x for x, l in zip(g, L) if l - L.min() <= thr]
            within.append(w); contains.append(pt in w); rng.append(float(L.max() - L.min()))
            resolved.append(int((gaps < 1e-4).sum())); argmin.append(g[int(L.argmin())])
            excl_prod.append(PROD not in w)
            for k, v in o["learned_p"].items(): lp.setdefault(k, []).append(v)
        out[f"{pt}_{reg}"] = {"n": len(rs), "within": within, "true_in_set": sum(contains), "product_excluded": sum(excl_prod),
            "argmin": argmin, "range_loss": rng, "resolved": resolved,
            "learned_p_median": {k: float(np.median(v)) for k, v in lp.items()}, "learned_p": lp}
json.dump(out, open(f"./summary_{FN}.json", "w"), indent=1)
for k, v in out.items():
    print("==", k, "true in set", v["true_in_set"], "/", v["n"], "product excluded", v["product_excluded"])
    print("  within", v["within"]); print("  argmin", v["argmin"], "range", np.round(v["range_loss"], 4), "resolved", v["resolved"])
    print("  learned p", {a: np.round(b, 3).tolist() for a, b in v["learned_p"].items()})
