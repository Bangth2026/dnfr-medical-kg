"""Train BioPathNet on one exported DNFR split, select the epoch by validation MRR (as BioPathNet's script/run.py
does), score every candidate tail of every test source, and rank with the DNFR protocol (score_ranks.py).

Usage: python bpn_run.py <biopathnet_repo> <split_dir> <out.json> [--gpus [0]|null] [--batch_size 8] [--epochs 8]
<split_dir> is the output of export_split.py. Writes <out.json> (metrics and per-query ranks, the schema of the other
baselines in results/) and <split_dir>/bpn_scores.tsv."""
import os, sys, json, math, argparse, random, logging
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("split_dir"); ap.add_argument("out")
ap.add_argument("--gpus", default="[0]"); ap.add_argument("--batch_size", type=int, default=8)
ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--seed", type=int, default=1024)
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.repo)); sys.path.insert(0, HERE)
import numpy as np, torch
from torchdrug import core, data as td_data, utils as td_utils
from biopathnet import dataset, layer, model, task, util   # noqa: F401  (registers the BioPathNet classes)
from score_ranks import ranks, metrics

split_dir = os.path.abspath(a.split_dir); out = os.path.abspath(a.out)
work = os.path.join(split_dir, "bpn_work"); os.makedirs(work, exist_ok=True)
cfg = util.load_config(os.path.join(HERE, "bpn_config.yaml"),
                       context=dict(output_dir=work, data_dir=split_dir, gpus=a.gpus, batch_size=a.batch_size, epochs=a.epochs))
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
os.chdir(work)
ds = core.Configurable.load_config_dict(cfg.dataset)
solver = util.build_solver(cfg, ds)


def load(path):
    state = torch.load(path, map_location=solver.device, weights_only=False)  # our own checkpoint
    for k in ["fact_graph", "fact_graph_supervision", "graph", "train_graph", "valid_graph", "test_graph",
              "full_valid_graph", "full_test_graph"]:
        state["model"].pop(k, None)
    solver.model.load_state_dict(state["model"], strict=False)


# training with validation-based epoch selection (script/run.py of BioPathNet)
best, best_epoch, history = -float("inf"), -1, []
for i in range(cfg.train.num_epoch):
    solver.model.split = "train"
    solver.train(num_epoch=1)
    solver.save(f"model_epoch_{solver.epoch}.pth")
    solver.model.split = "valid"
    m = solver.evaluate("valid")
    v = float(m[cfg.metric]) if not torch.is_tensor(m[cfg.metric]) else float(m[cfg.metric].item())
    history.append(v)
    if v > best:
        best, best_epoch = v, solver.epoch
load(f"model_epoch_{best_epoch}.pth")

# full score vectors for the test sources
q = json.load(open(os.path.join(split_dir, "queries.json")))
vocab = list(ds.entity_vocab); inv = {e: i for i, e in enumerate(vocab)}
rel = ds.inv_relation_vocab[q["relation"]]
cands = [c for c in q["candidates"] if c in inv]; cidx = torch.tensor([inv[c] for c in cands])
srcs = sorted({s for s, _ in q["test"]})
task_ = solver.model; task_.eval(); task_.split = "test"
scores = {}
with torch.no_grad():
    for i in range(0, len(srcs), a.batch_size):
        chunk = srcs[i:i + a.batch_size]
        h = torch.tensor([inv[s] for s in chunk]); t = cidx[:1].repeat(len(chunk)); r = torch.full_like(h, rel)
        batch = torch.stack([h, t, r], 1)
        if solver.device.type == "cuda":
            batch = td_utils.cuda(batch, device=solver.device)
        pred = task_.predict(batch)            # (B, 2, num_entity): [:, 0] scores every tail for (h, r, ?)
        tp = pred[:, 0, :].float().cpu()
        for j, s in enumerate(chunk):
            scores[s] = dict(zip(cands, tp[j, cidx].tolist()))
with open(os.path.join(split_dir, "bpn_scores.tsv"), "w") as f:
    f.write("source\tcandidate\tscore\n")
    for s, d in scores.items():
        for c, v in d.items():
            f.write(f"{s}\t{c}\t{v}\n")
rk = ranks(q, scores); met = metrics(rk)
met.update(best_epoch=best_epoch, valid_mrr_by_epoch=history, n_candidates_in_graph=len(cands), n_candidates=q["n_tail"])
json.dump(dict(task=q["task"], seed=q["seed"], split=q["split"], method="biopathnet", metrics=met, ranks=rk), open(out, "w"))
print("biopathnet", q["task"], q["seed"], {k: met[k] for k in ("MRR", "H1", "H10", "best_epoch")}, flush=True)
