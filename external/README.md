# External GNN baselines on the DNFR splits (BioPathNet, TxGNN)

These scripts run BioPathNet (Ruiz et al., Nat Biomed Eng 2025; github.com/emyyue/biopathnet) and TxGNN
(Huang et al., Nat Med 2024; github.com/mims-harvard/TxGNN) on exactly the leave-dyad-out splits of the paper and rank
with exactly its protocol (filtered ranking over every entity of the tail type, ties counted half). They need a GPU;
`DNFR_external_baselines_colab.ipynb` runs everything on Google Colab.

| File | Role |
| --- | --- |
| `export_split.py` | writes one split (background graph, training/validation/test pairs, entity types, queries with filter sets) |
| `score_ranks.py` | filtered ranks and metrics from full score vectors (same protocol as `Ranker` in `dnfr/dnfr.py`) |
| `bpn_config.yaml`, `bpn_run.py` | BioPathNet: train, select the epoch by validation MRR, score all candidate tails, rank |
| `patch_torchdrug.py` | compatibility patches for torchdrug 0.2.1 with current PyTorch and RDKit |
| `txgnn_run.py` | TxGNN on `pkg_ind`: imposes the DNFR split on TxGNN's PrimeKG graph, trains, scores, ranks |
| `make_notebook.py` | builds the Colab notebook |

Check of the protocol: ranking tails of the HKG split 0 by their number of training positives with `score_ranks.py`
reproduces the popularity baseline stored in `results/hkg_DpS.json` exactly (MRR 0.1544, MR 51.66).

BioPathNet hyperparameters are those of its own PrimeKG drug–disease configurations (6 layers of 32 dimensions,
DistMult messages, PNA aggregation, 64 strict negatives, Adam 1e-3, 8 epochs). TxGNN settings follow its README.
