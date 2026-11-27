# HEAL — Hub-Enhanced Adaptive Learning

Reproduction of the HEAL federated learning algorithm on Kubernetes environment, comparing five decentralised learning algorithms across four failure scenarios.

**Algorithms:** HEAL, FedAvg (FL), Gossip Learning, Epidemic Learning, Epidemic-Ring  
**Datasets:** MNIST, Spambase  
**Experiments:** E1 crash-free, E2 random crash, E3 hub crash + re-election, E4 churn

---

## Requirements

- Python 3.9+
- For cloud deployment: Docker and Kubernetes configuration.

---

## Local — Quick Test

```bash
bash scripts/run_local.sh
```


**Single algorithm:**
```bash
bash scripts/run_local.sh --exp e1 --algo heal --task mnist
bash scripts/run_local.sh --exp e1 --algo fl   --task spambase
```

Available values:
- `--exp`: `e1` `e2` `e3` `e4`
- `--algo`: `heal` `fl` `gossip` `epidemic` `epidemic-ring`
- `--task`: `mnist` `spambase`

**Install only (no run):**
```bash
bash scripts/run_local.sh --setup-only
```

**Plot from existing results:**
```bash
bash scripts/run_local.sh --plot-only
```

---

## Local — Manual Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install scikit-learn matplotlib seaborn pandas
```

**Full-scale run (100 nodes, 1000 cycles):**
```bash
python scripts/run_experiment.py --exp e1 --algo heal --task mnist \
    --n-nodes 100 --n-hubs 5 --n-cycles 1000
```

**Quick run (10 nodes, 30 cycles):**
```bash
python scripts/run_experiment.py --exp e1 --algo heal --task mnist --quick
```

**Key flags:**

| Flag | Default | Description |
|---|---|---|
| `--n-nodes` | 100 | Total nodes in simulation |
| `--n-hubs` | 5 | Hub count (HEAL only) |
| `--n-cycles` | 1000 | Training cycles |
| `--shards` | 2 | Non-IID level (2 = strong, 5 = mild) |
| `--n-sends` | 2 | Hubs each client contacts per cycle |
| `--hub-local-epochs` | 0 | Hub trains on own data before FedAvg (0 = off) |
| `--quick` | — | 10 nodes, 2 hubs, 30 cycles |

Results are saved to `./results/<exp>/<algo>/<task>/results.json`.

**Generate plots:**
```bash
python scripts/plot_results.py --results-dir ./results --out-dir ./results/plots
```

---

## Tests

```bash
source .venv/bin/activate
pytest tests/ -v
```
---

## Cloud Deployment (with Kubernetes)


### Prerequisites

- `kubectl` pointing at the target cluster
- A Docker artifactory

### 1. Build and push the Docker image

```bash
export ARTIFACTORY_USER=your-user
export ARTIFACTORY_TOKEN=your-token

bash scripts/deploy_cloud.sh build-push
```


### 2. Deploy all 40 experiments

```bash
bash k8s/deploy.sh
```

This applies in order:
1. `k8s/namespace.yaml` — creates namespace; eg: `keda`
2. `k8s/pvc.yaml` — 3 PVCs: `heal-data-pvc` (5Gi), `heal-checkpoints-pvc` (10Gi), `heal-results-pvc` (5Gi), all ReadWriteMany
3. `k8s/job-gen-data.yaml` — pre-generates non-IID data partitions
4. `k8s/experiments/*.yaml` — 40 experiment jobs (5 algorithms × 4 experiments × 2 datasets)


### 3. Monitor progress

```bash
bash k8s/status.sh
```

### 4. Collect results

```bash
bash k8s/collect_results.sh
```

Pulls all `results.json` files from `heal-results-pvc` to `./results/`.

### 5. Plot

```bash
source .venv/bin/activate
python scripts/plot_results.py --results-dir results/ --out-dir results/plots/
```

### 6. Delete

```bash
bash k8s/teardown.sh          # delete everything including PVCs
