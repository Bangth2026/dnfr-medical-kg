import json, glob, numpy as np
out = {}
for fam in ["ss", "hamacher"]:
    for name in ["iris", "wine", "breast_cancer"]:
        try: R = json.load(open(f"./more_{fam}_{name}.json"))
        except FileNotFoundError: continue
        P = []
        for r in R:
            grid = [float(k) for k in r["profile"]]
            L = np.array([v["train_loss"] for v in r["profile"].values()]); V = np.array([v["val_loss"] for v in r["profile"].values()])
            gaps = np.array([v["chain_gap"] for v in r["profile"].values()]); thr = r["threshold"]
            within = [g for g, l in zip(grid, L) if l - L.min() <= thr]
            P.append({"seed": r["seed"], "range": float(L.max() - L.min()), "argmin": grid[int(L.argmin())], "within": within,
                      "n_within": len(within), "val_argmin": grid[int(V.argmin())], "val_differs": grid[int(V.argmin())] != grid[int(L.argmin())],
                      "resolved": int((gaps < 1e-4).sum()), "resolved_1e3": int((gaps < 1e-3).sum()), "n_grid": len(grid),
                      "max_gap": float(gaps.max())})
        out[f"{fam}_{name}"] = P
        print("==", fam, name, "n", len(P))
        for p in P: print("  ", p)
json.dump(out, open("./summary_more.json", "w"), indent=1)
