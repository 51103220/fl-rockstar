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

## Cloud Deployment (Kubernetes)

### Prerequisites

- `kubectl` pointing at the target cluster
- Docker with access to a container registry

### Environment variables

| Variable | Default | Description |
|---|---|---|
| `REGISTRY` | `k8srepo.common.repositories.cloud.sap` | Container registry |
| `IMAGE_NAME` | `fl-rockstar` | Image name |
| `IMAGE_TAG` | `latest` | Image tag |
| `NAMESPACE` | `keda` | Kubernetes namespace |

### 1. Build and push the Docker image

```bash
export ARTIFACTORY_USER=your-user
export ARTIFACTORY_TOKEN=your-token

bash scripts/deploy_cloud.sh build-push

# Override registry:
REGISTRY=myregistry.example.com bash scripts/deploy_cloud.sh build-push
```

### 2. Deploy all 40 experiments

```bash
bash k8s/deploy.sh

# Single experiment only:
bash k8s/deploy.sh e1
```

This applies in order:
1. `k8s/namespace.yaml` — creates namespace
2. `k8s/pvc.yaml` — 3 PVCs: `heal-data-pvc` (5Gi), `heal-checkpoints-pvc` (10Gi), `heal-results-pvc` (5Gi), all ReadWriteMany
3. `k8s/job-gen-data.yaml` — pre-generates non-IID data partitions
4. `k8s/experiments/*.yaml` — 40 experiment jobs (5 algorithms × 4 experiments × 2 datasets)

### 3. Monitor progress

```bash
# Quick summary (done / total)
bash k8s/status.sh

# Detailed job table
kubectl get jobs -n "${NAMESPACE:-keda}" \
  -o custom-columns="JOB:.metadata.name,ACTIVE:.status.active,SUCCEEDED:.status.succeeded,FAILED:.status.failed,START:.status.startTime" \
  --sort-by=.metadata.name

# Jobs currently running
kubectl get jobs -n "${NAMESPACE:-keda}" --field-selector=status.active=1

# Failed jobs
kubectl get jobs -n "${NAMESPACE:-keda}" -o json \
  | python3 -c "
import json, sys
jobs = json.load(sys.stdin)['items']
failed = [j['metadata']['name'] for j in jobs if j.get('status', {}).get('failed', 0) > 0]
print('\n'.join(failed) if failed else 'No failed jobs')
"
```

### 4. Logs

Job name pattern: `heal-{exp}-{algo}-{task}` — e.g. `heal-e1-heal-mnist`

```bash
# Follow live
kubectl logs -f job/heal-e1-heal-mnist -n "${NAMESPACE:-keda}"

# Last 100 lines
kubectl logs job/heal-e1-heal-mnist -n "${NAMESPACE:-keda}" --tail=100

# Stream all running pods (requires stern)
stern -n "${NAMESPACE:-keda}" "heal-" --tail=20

# Dump all job logs to local files
mkdir -p logs
for job in $(kubectl get jobs -n "${NAMESPACE:-keda}" -o jsonpath='{.items[*].metadata.name}'); do
  kubectl logs job/$job -n "${NAMESPACE:-keda}" > logs/$job.log 2>&1
done
```

### 5. Inspect PVC results

```bash
# Spin up a debug pod to browse the results volume
kubectl run pvc-inspector --rm -it --restart=Never \
  --image=busybox -n "${NAMESPACE:-keda}" \
  --overrides='{"spec":{"volumes":[{"name":"r","persistentVolumeClaim":{"claimName":"heal-results-pvc"}}],"containers":[{"name":"pvc-inspector","image":"busybox","command":["sh"],"stdin":true,"tty":true,"volumeMounts":[{"mountPath":"/results","name":"r"}]}]}}' \
  -- sh
# Inside: ls /results/  |  find /results -name "results.json" | wc -l
```

### 6. Collect results

```bash
bash k8s/collect_results.sh
```

Pulls all `results.json` files from `heal-results-pvc` to `./results/`.

### 7. Plot

```bash
source .venv/bin/activate
python scripts/plot_results.py --results-dir results/ --out-dir results/plots/
```

### 8. Teardown

```bash
# Delete jobs only (keep PVCs / data)
kubectl delete jobs -n "${NAMESPACE:-keda}" --all

# Full teardown (deletes everything including PVCs)
bash k8s/teardown.sh
```

### Troubleshooting

| Symptom | Command |
|---|---|
| Job stuck in Pending | `kubectl describe pod <pod> -n <ns>` → check Events for scheduling errors |
| OOMKilled | `kubectl describe pod <pod> -n <ns>` → look for `OOMKilled`; increase memory limit in YAML |
| ImagePullBackOff | `kubectl describe pod <pod> -n <ns>` → check image name / registry credentials |
| PVC not bound | `kubectl describe pvc -n <ns>` → check StorageClass availability |
| Job failed, retry | `kubectl delete job <name> -n <ns> && kubectl apply -f k8s/experiments/<name>.yaml` |

---

## Project Structure

```
fl-rockstar/
├── src/
│   ├── data/          # MNIST and Spambase non-IID loaders
│   ├── model/         # LeNet-5, Logistic Regression
│   ├── simulation/    # HealClient, HealHub, run_simulation
│   ├── topology/      # Elevator, Ring, Gossip topology builders
│   ├── failures/      # Crash and churn injectors
│   └── evaluation/    # Accuracy metrics
├── scripts/
│   ├── run_experiment.py   # single experiment runner
│   ├── run_local.sh        # local quick-test entry point
│   ├── deploy_cloud.sh     # Docker build/push + kubectl helpers
│   ├── gen_data.py         # pre-generate data for k8s pods
│   └── plot_results.py     # generate accuracy plots
├── k8s/               # Kubernetes manifests and deploy scripts
├── notebooks/         # Exploratory notebooks (00–02)
├── tests/             # pytest unit tests
└── results/           # experiment outputs (gitignored except structure)
```

---

## Reproducing Paper Results

Full reproduction (100 nodes, 1000 cycles, all algorithms and datasets):

```bash
# Local (slow — use for single runs)
python scripts/run_experiment.py --exp e1 --algo heal --task mnist \
    --n-nodes 100 --n-hubs 5 --n-cycles 1000 --seed 42

# Cloud (all 40 jobs in parallel on Kubernetes)
bash scripts/deploy_cloud.sh build-push
bash k8s/deploy.sh
bash k8s/collect_results.sh
python scripts/plot_results.py --results-dir results/ --out-dir results/plots/
```
