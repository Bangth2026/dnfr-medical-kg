"""Numerical check of Proposition 2: for p < 0, T_p(mu) = phi_p^{-1}(prod phi_p(mu_i)), phi_p(x) = exp((x^p - 1)/p).
Evaluated in log space: log phi_p(x) = (x^p - 1)/p, phi_p^{-1}(y) = (1 + p log y)^(1/p)."""
import numpy as np
rng = np.random.default_rng(0)
worst = 0.0
for p in [-5, -2, -1, -0.3, -0.01]:
    for L in [2, 3]:
        mu = rng.uniform(0.01, 0.99, (100000, L))
        T = (np.sum(mu ** p, 1) - (L - 1)) ** (1 / p)
        T2 = (1 + p * np.sum((mu ** p - 1) / p, 1)) ** (1 / p)
        err = float(np.max(np.abs(T - T2) / T)); worst = max(worst, err)
        print(f"p={p:6} L={L}: max relative error {err:.2e}")
print("worst", f"{worst:.2e}")
