"""Train TxGNN (Huang et al., Nat Med 2024) on a DNFR PrimeKG split (task pkg_ind) and rank with the DNFR protocol.

Usage: python txgnn_run.py <split_dir> <txgnn_data_dir> <out.json> [--pretrain_epochs 2] [--finetune_epochs 500]
<split_dir> is the output of export_split.py for pkg_ind. TxGNN downloads its own PrimeKG files into <txgnn_data_dir>.
The DNFR split is imposed on TxGNN's graph: every drug-disease edge (indication, contraindication, off-label use)
between a validation or test pair is removed from training (leave-dyad-out) and becomes a validation or test edge.
Drugs and diseases are matched to TxGNN's nodes by type and name; unmatched candidate diseases share the lowest score.
Model settings follow the TxGNN README (n_hid = n_inp = n_out = 100, proto = True, proto_num = 3,
sim_measure = all_nodes_profile, agg_measure = rarity; pretrain lr 1e-3, batch 1024; finetune lr 5e-4)."""
import os, sys, json, argparse
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from score_ranks import ranks, metrics

if not hasattr(pd.DataFrame, "append"):   # TxGNN uses DataFrame.append, removed in pandas 2
    pd.DataFrame.append = lambda self, other, ignore_index=False, **k: pd.concat([self, other], ignore_index=ignore_index)

ap = argparse.ArgumentParser()
ap.add_argument("split_dir"); ap.add_argument("data_dir"); ap.add_argument("out")
ap.add_argument("--pretrain_epochs", type=int, default=2); ap.add_argument("--finetune_epochs", type=int, default=500)
ap.add_argument("--device", default="cuda:0"); ap.add_argument("--chunk", type=int, default=16)
a = ap.parse_args()
import torch
from txgnn import TxData, TxGNN
from txgnn.utils import preprocess_kg, reverse_rel_generation

DD = ["indication", "contraindication", "off-label use"]
split_dir, data_dir = os.path.abspath(a.split_dir), os.path.abspath(a.data_dir)
q = json.load(open(os.path.join(split_dir, "queries.json")))
assert q["task"] == "pkg_ind", "TxGNN is run on the PrimeKG task pkg_ind"
tag = 90000 + int(q["seed"]) if q["split"] == "random" else 91000 + int(q["seed"])

txd = TxData(data_folder_path=data_dir)            # downloads kg.csv, node.csv, edges.csv on first use
if not os.path.exists(os.path.join(data_dir, "kg_directed.csv")):
    preprocess_kg(data_dir, "random")
kgd = pd.read_csv(os.path.join(data_dir, "kg_directed.csv"))
raw = pd.read_csv(os.path.join(data_dir, "kg.csv"), usecols=["x_id", "x_type", "x_name", "y_id", "y_type", "y_name"], low_memory=False)
conv = lambda x: str(int(float(x))) if str(x).replace(".", "", 1).isdigit() else str(x)
name2id = {}
for side in ("x", "y"):
    for ty, i, nm in raw[[f"{side}_type", f"{side}_id", f"{side}_name"]].drop_duplicates().values:
        name2id.setdefault((ty, str(nm)), set()).add(conv(i))
id2idx = {}
for side in ("x", "y"):
    for ty, i, ix in kgd[[f"{side}_type", f"{side}_id", f"{side}_idx"]].drop_duplicates().values:
        id2idx[(ty, conv(i))] = int(ix)
lab = pd.read_csv(os.path.join(split_dir, "entity_labels.tsv"), sep="\t", header=None, names=["e", "ty", "name"],
                  keep_default_na=False)
def txidx(e, ty, name):
    ids = name2id.get((ty, str(name)), set())
    hits = {id2idx[(ty, i)] for i in ids if (ty, i) in id2idx}
    return hits.pop() if len(hits) == 1 else None
tymap = {"drug": "drug", "disease": "disease"}
emap = {r.e: txidx(r.e, tymap[r.ty], r.name) for r in lab.itertuples() if r.ty in tymap}

def dyads(fname):
    out = set()
    for line in open(os.path.join(split_dir, fname)):
        s, _, t = line.rstrip("\n").split("\t")
        if emap.get(s) is not None and emap.get(t) is not None:
            out.add((emap[s], emap[t]))
    return out
va, te = dyads("valid.txt"), dyads("test.txt")
n_te = sum(1 for _ in open(os.path.join(split_dir, "test.txt")))
print(f"matched {sum(v is not None for v in emap.values())}/{len(emap)} drugs and diseases; "
      f"test pairs matched {len(te)}/{n_te}", flush=True)

# impose the split on TxGNN's directed graph
dd = kgd.relation.isin(DD)
pair = [(int(x), int(y)) if xt == "drug" else (int(y), int(x)) for x, y, xt in kgd[["x_idx", "y_idx", "x_type"]].values]
pair = pd.Series(pair, index=kgd.index)
in_va = dd & pair.isin(va); in_te = dd & pair.isin(te)
unique_rel = kgd[["x_type", "relation", "y_type"]].drop_duplicates()
folder = os.path.join(data_dir, f"random_{tag}"); os.makedirs(folder, exist_ok=True)
for name, sel in (("train", ~(in_va | in_te)), ("valid", in_va), ("test", in_te)):
    reverse_rel_generation(kgd, kgd[sel].reset_index(drop=True), unique_rel).to_csv(os.path.join(folder, f"{name}.csv"), index=False)
txd.prepare_split(split="random", seed=tag)        # loads the files written above

model = TxGNN(data=txd, weight_bias_track=False, proj_name="TxGNN", exp_name=f"dnfr_{tag}", device=a.device)
model.model_initialize(n_hid=100, n_inp=100, n_out=100, proto=True, proto_num=3, attention=False,
                       sim_measure="all_nodes_profile", agg_measure="rarity", num_walks=200, path_length=2)
model.pretrain(n_epoch=a.pretrain_epochs, learning_rate=1e-3, batch_size=1024, train_print_per_n=20)
model.finetune(n_epoch=a.finetune_epochs, learning_rate=5e-4, train_print_per_n=5, valid_per_n=20,
               save_name=os.path.join(split_dir, "txgnn_finetune_log.pkl"))

# score every candidate disease for every test drug
etype = ("drug", "indication", "disease")
cand = [(c, emap.get(c)) for c in q["candidates"]]
cand_ok = [(c, i) for c, i in cand if i is not None]
srcs = sorted({s for s, _ in q["test"]})
scores = {}
for k in range(0, len(srcs), a.chunk):
    chunk = [s for s in srcs[k:k + a.chunk] if emap.get(s) is not None]
    if not chunk:
        continue
    df = pd.DataFrame([(emap[s], "indication", i) for s in chunk for _, i in cand_ok], columns=["x_idx", "relation", "y_idx"])
    with torch.no_grad():
        out = model.predict(df)
    sc = out[etype].detach().float().cpu().numpy().reshape(len(chunk), len(cand_ok))
    for j, s in enumerate(chunk):
        scores[s] = {c: float(v) for (c, _), v in zip(cand_ok, sc[j])}
for s in srcs:                                     # unmatched drugs: every candidate tied
    scores.setdefault(s, {c: 0.0 for c, _ in cand_ok} or {q["candidates"][0]: 0.0})
rk = ranks(q, scores); met = metrics(rk)
met.update(test_pairs_matched=len(te), n_test=n_te, n_candidates_matched=len(cand_ok), n_candidates=q["n_tail"],
           pretrain_epochs=a.pretrain_epochs, finetune_epochs=a.finetune_epochs)
json.dump(dict(task=q["task"], seed=q["seed"], split=q["split"], method="txgnn", metrics=met, ranks=rk), open(a.out, "w"))
print("txgnn", q["task"], q["seed"], {k: met[k] for k in ("MRR", "H1", "H10")}, flush=True)
