"""Export one leave-dyad-out split of a DNFR task for external link predictors (BioPathNet, TxGNN).

Usage: python export_split.py <task> <seed> <outdir> [--split random|tail]

The split, the removal of every edge between a validation or test pair (leave-dyad-out) and the candidate set are
exactly those of dnfr/run_task.py and dnfr/anyburl_run.py. Files written to <outdir>:
  train1.txt          background graph: every non-target relation of the training graph (h, r, t; tab separated)
  train2.txt          training positives of the target relation, oriented source -> tail
  valid.txt, test.txt validation and test pairs of the target relation, oriented source -> tail
  entity_types.txt    entity -> integer type id;  entity_names.txt: entity -> entity
  entity_labels.tsv   entity, type and name of every node of the source graph
  queries.json        test queries, the filter set of each source (all known tails, every split) and the candidate
                      tails (all entities of the tail type), used by score_ranks.py
Entities are written as <type>_<index> with the indices of the graph pickles in data/."""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "dnfr"))
import numpy as np
from run_task import TASKS, load_kg, positives, split, split_by_tail


def ent(ty, i):
    return f"{ty}_{int(i)}"


def export(task, seed, out, mode="random"):
    spec = TASKS[task]; kg = load_kg(spec["kg"])
    pos = positives(kg, spec); sources = np.unique(pos[:, 0]); loc = {s: i for i, s in enumerate(sources)}
    posl = np.stack([[loc[s] for s in pos[:, 0]], pos[:, 1]], 1)
    tr, va, te = (split if mode == "random" else split_by_tail)(posl, seed)
    removed = {(spec["s"], spec["t"]): np.concatenate([sources[va[:, 0]].astype(np.int64) * 10**7 + va[:, 1],
                                                       sources[te[:, 0]].astype(np.int64) * 10**7 + te[:, 1]])}
    kg_s = kg.copy_without(removed)
    os.makedirs(out, exist_ok=True)
    rel = spec["rel"].replace(" ", "_")
    types = {}
    def reg(ty, i):
        e = ent(ty, i); types.setdefault(e, ty); return e
    n_bg = 0
    with open(f"{out}/train1.txt", "w") as f:
        for r, d in kg_s.rels.items():
            if r == spec["rel"]:
                continue
            rn = r.replace(" ", "_")
            for h, t in zip(d["h"], d["t"]):
                f.write(f"{reg(d['src'], h)}\t{rn}\t{reg(d['dst'], t)}\n"); n_bg += 1
    def write(name, qs):
        with open(f"{out}/{name}.txt", "w") as f:
            for s, t in qs:
                f.write(f"{reg(spec['s'], sources[s])}\t{rel}\t{reg(spec['t'], t)}\n")
    write("train2", tr); write("valid", va); write("test", te)
    tid = {ty: i for i, ty in enumerate(sorted(set(types.values())))}
    with open(f"{out}/entity_types.txt", "w") as f:
        for e, ty in types.items():
            f.write(f"{e}\t{tid[ty]}\n")
    with open(f"{out}/entity_names.txt", "w") as f:
        for e in types:
            f.write(f"{e}\t{e}\n")
    with open(f"{out}/entity_labels.tsv", "w") as f:   # entity -> name in the source graph (used to map to TxGNN)
        for ty, nm in kg.names.items():
            for i, n in enumerate(nm):
                f.write(f"{ent(ty, i)}\t{ty}\t{n}\n")
    known = {}
    for s, t in posl:
        known.setdefault(int(s), set()).add(int(t))
    q = dict(task=task, seed=seed, split=mode, relation=rel, source_type=spec["s"], tail_type=spec["t"],
             n_tail=int(kg.n(spec["t"])),
             test=[[ent(spec["s"], sources[s]), ent(spec["t"], t)] for s, t in te],
             filter={ent(spec["s"], sources[s]): sorted(ent(spec["t"], x) for x in known[int(s)]) for s in np.unique(te[:, 0])},
             candidates=[ent(spec["t"], i) for i in range(kg.n(spec["t"]))])
    json.dump(q, open(f"{out}/queries.json", "w"))
    print(f"{task} seed {seed}: {n_bg} background edges, {len(tr)}/{len(va)}/{len(te)} train/valid/test pairs, "
          f"{len(types)} entities, {q['n_tail']} candidate tails -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task"); ap.add_argument("seed", type=int); ap.add_argument("out")
    ap.add_argument("--split", default="random", choices=["random", "tail"])
    a = ap.parse_args()
    export(a.task, a.seed, a.out, a.split)
