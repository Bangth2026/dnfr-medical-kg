"""Re-run the converged profiles of the TSK check with more independent fits per grid point (NSTART)
to resolve the profiles. Same data splits, model, penalty and fitting as tsk_identifiability.py."""
import json, sys, time, torch
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import tsk_identifiability as T

def run(name, seed, nstart):
    Xtr, ytr, Xva, yva, Xte, yte, K = T.data(name, seed)
    N = len(ytr); res = {"dataset": name, "seed": seed, "N_train": N, "threshold": 3.841 / (2 * N), "nstart": nstart}
    prof = {}
    grid = T.GRID if T.FAMILY == "ss" else [g for g in T.HGRID if g > 0]
    for p in grid:
        fits = []
        for k in range(nstart):
            m = T.train_adam(T.TSK(Xtr, K, 6, 1000 * seed + k, 0), Xtr, ytr, Xva, yva, learn_p=False, p_fixed=p)
            L = T.lbfgs_fit(m, Xtr, ytr, p)
            vl, va = T.evaluate(m, Xva, yva, p); tl, ta = T.evaluate(m, Xte, yte, p)
            fits.append({"train_loss": L, "val_loss": vl, "val_acc": va, "test_loss": tl, "test_acc": ta})
        fits.sort(key=lambda v: (v["train_loss"] != v["train_loss"], v["train_loss"]))
        prof[str(p)] = dict(fits[0], chain_gap=fits[1]["train_loss"] - fits[0]["train_loss"],
                            chain_losses=[f["train_loss"] for f in fits])
    res["profile"] = prof
    return res

if __name__ == "__main__":
    name, seeds, out, fam, nstart = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
    T.FAMILY = fam
    R = []
    for s in [int(x) for x in seeds.split(",")]:
        t = time.time(); r = run(name, s, nstart); r["seconds"] = time.time() - t; R.append(r)
        print(name, fam, s, round(r["seconds"]), flush=True); json.dump(R, open(out, "w"), indent=1)
