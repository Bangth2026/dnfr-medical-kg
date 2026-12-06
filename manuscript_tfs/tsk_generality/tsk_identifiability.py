"""Generality check: is a Schweizer-Sklar t-norm parameter identified in a standard zero-order TSK
neuro-fuzzy classifier trained by gradient descent? Datasets bundled with scikit-learn (offline)."""
import json, math, sys, time
import numpy as np, torch
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

def data(name, seed):
    X, y = {"iris": load_iris, "wine": load_wine, "breast_cancer": load_breast_cancer}[name](return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    Xva, Xte, yva, yte = train_test_split(Xte, yte, test_size=0.5, stratify=yte, random_state=seed)
    sc = StandardScaler().fit(Xtr); Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    d = min(5, X.shape[1])
    if X.shape[1] > d:
        pca = PCA(d, random_state=0).fit(Xtr); Xtr, Xva, Xte = pca.transform(Xtr), pca.transform(Xva), pca.transform(Xte)
        s2 = StandardScaler().fit(Xtr); Xtr, Xva, Xte = s2.transform(Xtr), s2.transform(Xva), s2.transform(Xte)
    t = lambda a: torch.tensor(a)
    return t(Xtr), t(ytr), t(Xva), t(yva), t(Xte), t(yte), int(y.max() + 1)

def tnorm_log(logmu, p):
    """log T_p over the last axis for p <= 0 (strict range), numerically stable. logmu: (..., D)."""
    p = float(p) if not torch.is_tensor(p) else p
    if (not torch.is_tensor(p)) and abs(p) < 1e-9:
        return logmu.sum(-1)
    D = logmu.shape[-1]
    a = p * logmu                                   # >= 0 for p < 0
    lse = torch.logsumexp(a, -1)
    big = lse + torch.log1p(-(D - 1) * torch.exp(-lse).clamp(max=1.0 / (D - 1) * 0.999999))
    small = torch.log1p(torch.expm1(a.clamp(max=30.0)).sum(-1))
    inner = torch.where(lse > math.log(D) + 1.0, big, small)
    return inner / p

FAMILY = "ss"   # "ss": Schweizer-Sklar p in (-5,0]; "hamacher": Hamacher lambda >= 0 (lambda=1 is the product)

def hamacher_log(logmu, lam):
    """log of the Hamacher t-norm H_lam folded over the last axis (associative)."""
    x = torch.exp(logmu.clamp(min=-700.0))
    t = x[..., 0]
    for d in range(1, x.shape[-1]):
        y = x[..., d]
        t = t * y / (lam + (1 - lam) * (t + y - t * y)).clamp(min=1e-300)
    return torch.log(t.clamp(min=1e-300))

class TSK(torch.nn.Module):
    def __init__(self, X, K, R, seed, p0):
        super().__init__()
        g = np.random.default_rng(seed)
        km = KMeans(R, n_init=5, random_state=seed).fit(X.numpy())
        self.c = torch.nn.Parameter(torch.tensor(km.cluster_centers_))
        self.logs = torch.nn.Parameter(torch.zeros(R, X.shape[1]))
        self.W = torch.nn.Parameter(torch.tensor(g.normal(0, 0.1, (R, K))))
        self.theta = torch.nn.Parameter(torch.tensor(float(np.log((p0 + 5) / (1 - (p0 + 5) / 5) / 5)) if False else 0.0))
        self.p_fixed = None
    def logmu(self, X):
        s = torch.exp(self.logs)
        return -0.5 * ((X[:, None, :] - self.c[None]) / s[None]) ** 2      # (N,R,D)
    def forward(self, X, p):
        lf = tnorm_log(self.logmu(X), p) if FAMILY == "ss" else hamacher_log(self.logmu(X), p)
        w = torch.softmax(lf, -1)                                            # normalized firing
        return w @ self.W

def bounded(theta):  # SS: p in (-5, 0); Hamacher: lambda = exp(theta) in (0, inf)
    return -5 * torch.sigmoid(theta) if FAMILY == "ss" else torch.exp(theta)
def theta_of(p):
    if FAMILY != "ss": return math.log(max(p, 1e-6))
    q = -p / 5; q = min(max(q, 1e-6), 1 - 1e-6); return math.log(q / (1 - q))

LAM = 1e-3
def loss_fn(m, X, y, p):
    return torch.nn.functional.cross_entropy(m(X, p), y) + LAM * ((m.W ** 2).sum() + (m.logs ** 2).sum())

def train_adam(m, X, y, Xva, yva, learn_p, p_fixed=0.0, epochs=600, lr=0.05, frozen_mf=False):
    params = [m.W] + ([] if frozen_mf else [m.c, m.logs]) + ([m.theta] if learn_p else [])
    opt = torch.optim.Adam(params, lr=lr); best = (1e9, None)
    for ep in range(epochs):
        opt.zero_grad(); p = bounded(m.theta) if learn_p else p_fixed
        L = loss_fn(m, X, y, p); L.backward(); opt.step()
        if ep % 10 == 9:
            with torch.no_grad():
                pv = bounded(m.theta) if learn_p else p_fixed
                vl = float(loss_fn(m, Xva, yva, pv))
            if vl < best[0]: best = (vl, {k: v.detach().clone() for k, v in m.state_dict().items()})
    m.load_state_dict(best[1]); return m

def lbfgs_fit(m, X, y, p, frozen_mf=False):
    params = [m.W] + ([] if frozen_mf else [m.c, m.logs])
    opt = torch.optim.LBFGS(params, lr=1, max_iter=1500, tolerance_grad=1e-9, tolerance_change=1e-12,
                            history_size=50, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); L = loss_fn(m, X, y, p); L.backward(); return L
    prev = float("inf")
    for _ in range(4):                      # restart L-BFGS until the loss stops changing
        opt.step(closure)
        with torch.no_grad(): cur = float(loss_fn(m, X, y, p))
        if abs(prev - cur) < 1e-10: break
        prev = cur
    return cur

def evaluate(m, X, y, p):
    with torch.no_grad():
        out = m(X, p); return float(torch.nn.functional.cross_entropy(out, y)), float((out.argmax(1) == y).double().mean())
# note: the objective profiled is the penalised training loss (cross-entropy + LAM * L2); the threshold uses N

GRID = [-5, -3, -2, -1, -0.5, -0.25, 0.0]
NSTART = 4
HGRID = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]

def run(name, seed, R=6):
    Xtr, ytr, Xva, yva, Xte, yte, K = data(name, seed)
    N = len(ytr); thr = 3.841 / (2 * N)      # in mean-loss units (loss is a mean over N)
    res = {"dataset": name, "seed": seed, "N_train": N, "threshold": thr}
    # (a) learned p vs fixed product, Adam, same init
    PROD = 0.0 if FAMILY == "ss" else 1.0
    m_prod = train_adam(TSK(Xtr, K, R, seed, 0), Xtr, ytr, Xva, yva, learn_p=False, p_fixed=PROD)
    res["product"] = dict(zip(["test_loss", "test_acc"], evaluate(m_prod, Xte, yte, PROD)))
    starts = {}
    for p0 in ([-3.0, -1.0, -0.1] if FAMILY == "ss" else [0.1, 1.5, 6.0]):
        m = TSK(Xtr, K, R, seed, p0); m.theta.data = torch.tensor(theta_of(p0))
        m = train_adam(m, Xtr, ytr, Xva, yva, learn_p=True)
        pl = float(bounded(m.theta)); tl, ta = evaluate(m, Xte, yte, pl)
        starts[str(p0)] = {"p_final": pl, "test_loss": tl, "test_acc": ta}
    res["learned_restarts"] = starts
    # (d) frozen memberships: learned p vs product
    fz = {}
    for lab, learn in [("product", False), ("learned", True)]:
        st = -0.1 if FAMILY == "ss" else 1.5
        m = TSK(Xtr, K, R, seed, st); m.theta.data = torch.tensor(theta_of(st))
        m = train_adam(m, Xtr, ytr, Xva, yva, learn_p=learn, p_fixed=PROD, frozen_mf=True)
        pl = float(bounded(m.theta)) if learn else PROD
        tl, ta = evaluate(m, Xte, yte, pl); fz[lab] = {"p": pl, "test_loss": tl, "test_acc": ta}
    res["frozen_mf"] = fz
    # (c) converged profile: at every grid value of p, NSTART independent fits (k-means seed and weight
    # initialisation varied; Adam with validation early stopping, then L-BFGS to convergence); the profile takes
    # the lowest penalised training loss, and chain_gap is the gap between the two lowest
    prof = {}
    for p in (GRID if FAMILY == "ss" else HGRID):
        fits = []
        for k in range(NSTART):
            m = train_adam(TSK(Xtr, K, R, 1000 * seed + k, 0), Xtr, ytr, Xva, yva, learn_p=False, p_fixed=p)
            L = lbfgs_fit(m, Xtr, ytr, p)
            vl, va = evaluate(m, Xva, yva, p); tl, ta = evaluate(m, Xte, yte, p)
            fits.append({"train_loss": L, "val_loss": vl, "val_acc": va, "test_loss": tl, "test_acc": ta})
        fits.sort(key=lambda v: (v["train_loss"] != v["train_loss"], v["train_loss"]))  # failed (NaN) fits last
        prof[str(p)] = dict(fits[0], chain_gap=fits[1]["train_loss"] - fits[0]["train_loss"],
                            chain_losses=[f["train_loss"] for f in fits])
    res["profile"] = prof
    return res

if __name__ == "__main__":
    if len(sys.argv) > 4: FAMILY = sys.argv[4]
    out = []
    for name in sys.argv[1].split(","):
        seeds = [int(x) for x in sys.argv[2].split(",")] if "," in sys.argv[2] else range(int(sys.argv[2]))
        for seed in seeds:
            t = time.time(); r = run(name, seed); r["seconds"] = time.time() - t; out.append(r)
            print(name, seed, round(r["seconds"], 1), flush=True)
            json.dump(out, open(sys.argv[3], "w"), indent=1)
