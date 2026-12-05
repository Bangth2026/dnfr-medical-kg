import json, sys, numpy as np
PRE = sys.argv[1] if len(sys.argv) > 1 else "res"
STARTS = ["-3.0", "-1.0", "-0.1"] if PRE == "res" else ["0.1", "1.5", "6.0"]
from scipy.stats import spearmanr
rows = {}
for name in ["iris", "wine", "breast_cancer"]:
    try: R = json.load(open(f"/home/claude/tsk/{PRE}_{name}.json"))
    except FileNotFoundError: continue
    S = {"n": len(R), "N_train": R[0]["N_train"], "threshold": R[0]["threshold"]}
    # restarts
    for p0 in STARTS:
        S["p_final_" + p0] = [r["learned_restarts"][p0]["p_final"] for r in R]
    S["learned_minus_product_testloss"] = [np.mean([r["learned_restarts"][k]["test_loss"] for k in r["learned_restarts"]]) - r["product"]["test_loss"] for r in R]
    S["learned_minus_product_testacc"] = [np.mean([r["learned_restarts"][k]["test_acc"] for k in r["learned_restarts"]]) - r["product"]["test_acc"] for r in R]
    S["frozen_learned_p"] = [r["frozen_mf"]["learned"]["p"] for r in R]
    S["frozen_learned_minus_product_testloss"] = [r["frozen_mf"]["learned"]["test_loss"] - r["frozen_mf"]["product"]["test_loss"] for r in R]
    DROP = {"0.0"} if PRE == "resH" else set()   # Hamacher lambda = 0: every fit failed numerically on wine
    for r in R: r["profile"] = {k: v for k, v in r["profile"].items() if k not in DROP}
    grid = [float(k) for k in R[0]["profile"]]
    prof = []
    for r in R:
        L = np.array([r["profile"][str(g) if str(g) in r["profile"] else repr(g)]["train_loss"] for g in grid]) if False else np.array([v["train_loss"] for v in r["profile"].values()])
        V = np.array([v["val_loss"] for v in r["profile"].values()])
        gaps = np.array([v["chain_gap"] for v in r["profile"].values()])
        thr = r["threshold"]
        within = [g for g, l in zip(grid, L) if l - L.min() <= thr]
        prof.append({"seed": r["seed"], "range_loss": float(L.max() - L.min()), "argmin": grid[int(L.argmin())],
                     "within": within, "val_argmin": grid[int(V.argmin())],
                     "val_argmin_excess": float(L[int(V.argmin())] - L.min()), "resolved": int((gaps < 1e-4).sum()),
                     "max_gap": float(gaps.max()), "test_acc_range": float(np.ptp([v["test_acc"] for v in r["profile"].values()]))})
    S["profiles"] = prof
    rows[name] = S
json.dump(rows, open(f"/home/claude/tsk/summary_{PRE}.json", "w"), indent=1)
for k, S in rows.items():
    print("==", k, "n=", S["n"], "N=", S["N_train"], "thr=%.4f" % S["threshold"])
    for p0 in STARTS: print("  p_final from", p0, np.round(S["p_final_" + p0], 2))
    print("  learned-product test loss", np.round(S["learned_minus_product_testloss"], 3), "acc", np.round(S["learned_minus_product_testacc"], 3))
    print("  frozen: learned p", np.round(S["frozen_learned_p"], 3), "Δloss", np.round(S["frozen_learned_minus_product_testloss"], 4))
    for pr in S["profiles"]: print("  ", pr)
