set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

REGISTRY="${REGISTRY:-k8srepo.common.repositories.cloud.sap}"
IMAGE_NAME="${IMAGE_NAME:-fl-rockstar}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
IMAGE="${REGISTRY}/${IMAGE_NAME}:${IMAGE_TAG}"
NS="${NAMESPACE:-keda}"
EXP="${2:-all}"

case "${1:-help}" in
  build-push)
    echo "Building image and pushing to ${REGISTRY}..."
    : "${ARTIFACTORY_USER:?Set ARTIFACTORY_USER}"
    : "${ARTIFACTORY_TOKEN:?Set ARTIFACTORY_TOKEN}"
    echo "${ARTIFACTORY_TOKEN}" | docker login "${REGISTRY}" \
      --username "${ARTIFACTORY_USER}" --password-stdin
    docker build -f "${REPO_ROOT}/Dockerfile" -t "${IMAGE}" "${REPO_ROOT}"
    docker push "${IMAGE}"
    ;;

  deploy)
    echo "Deploying to namespace: ${NS} (exp=${EXP})..."
    bash "${REPO_ROOT}/k8s/deploy.sh" "${EXP}"
    ;;

  status)
    echo "=== Job status in ${NS} ==="
    kubectl get jobs -n "${NS}" \
      -o custom-columns="JOB:.metadata.name,ACTIVE:.status.active,SUCCEEDED:.status.succeeded,FAILED:.status.failed" \
      --sort-by=.metadata.name
    ;;

  logs)
    JOB="${3:?Usage: $0 logs <job-name>}"
    kubectl logs -f "job/${JOB}" -n "${NS}"
    ;;

  teardown)
    echo "Tearing down namespace ${NS}..."
    bash "${REPO_ROOT}/k8s/teardown.sh"
    ;;

  *)
    echo "Usage: $0 {build-push|deploy [exp]|status|logs <job-name>|teardown}"
    echo ""
    echo "  build-push          Build Docker image and push to registry"
    echo "  deploy [e1|e2|all]  Deploy experiment jobs to Kubernetes (default: all)"
    echo "  status              Show job status"
    echo "  logs <job-name>     Stream logs from a job"
    echo "  teardown            Delete all resources in namespace"
    echo ""
    echo "Environment variables (override defaults):"
    echo "  REGISTRY     Container registry  (default: k8srepo.common.repositories.cloud.sap)"
    echo "  IMAGE_NAME   Image name          (default: fl-rockstar)"
    echo "  IMAGE_TAG    Image tag           (default: latest)"
    echo "  NAMESPACE    Kubernetes namespace (default: keda)"
    exit 1
    ;;
esac
