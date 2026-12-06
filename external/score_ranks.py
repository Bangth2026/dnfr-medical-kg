"""Filtered ranks and metrics, with the protocol of DNFR's Ranker (dnfr/dnfr.py), from full score vectors.

Usage: python score_ranks.py <queries.json> <scores.tsv> <method> <out.json>
scores.tsv: one line per (source, candidate tail, score), tab separated, header optional. Candidates missing from
the file (e.g. entities absent from the external model's graph) share the lowest score, as tails without paths do
in DNFR. For each test pair the other known tails of its source (every split) are filtered out; ties count half."""
import sys, json, csv
import numpy as np
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "dnfr"))


def metrics(r):
    r = np.asarray(r, float)
    return dict(MRR=float(np.mean(1 / r)), H1=float(np.mean(r <= 1)), H3=float(np.mean(r <= 3)),
                H10=float(np.mean(r <= 10)), MR=float(np.mean(r)))


def ranks(q, scores):
    cand = q["candidates"]; out = []
    for s, t in q["test"]:
        sc = scores.get(s, {})
        lo = min(sc.values()) - 1.0 if sc else 0.0
        filt = set(q["filter"][s]) - {t}
        zt = sc.get(t, lo)
        z = np.array([sc.get(c, lo) for c in cand if c != t and c not in filt])
        out.append(1 + float((z > zt).sum()) + float((z == zt).sum()) / 2.0)
    return out


def read_scores(path):
    sc = {}
    with open(path) as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) < 3 or row[0] == "source":
                continue
            sc.setdefault(row[0], {})[row[1]] = float(row[2])
    return sc


if __name__ == "__main__":
    q = json.load(open(sys.argv[1])); sc = read_scores(sys.argv[2])
    missing = sum(1 for s, _ in q["test"] if s not in sc)
    assert missing == 0, f"{missing} test sources have no scores"
    r = ranks(q, sc); m = metrics(r)
    json.dump(dict(task=q["task"], seed=q["seed"], split=q["split"], method=sys.argv[3], metrics=m, ranks=r),
              open(sys.argv[4], "w"))
    print(sys.argv[3], q["task"], q["seed"], m)
