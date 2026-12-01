#!/usr/bin/env bash
# One-time Google Cloud setup for deploying Loadly to Cloud Run from GitHub Actions.
#
# Run it in Cloud Shell (gcloud is already logged in as you, the project owner):
#
#   git clone https://github.com/Riwan000/Loadly.git && cd Loadly
#   bash deploy/cloudrun/setup.sh PROJECT_ID [REGION] [GITHUB_REPO]
#
# REGION defaults to us-central1 (a Tier 1 region, where the Cloud Run free tier is
# largest) and GITHUB_REPO to Riwan000/Loadly. The same values can be passed as the
# environment variables PROJECT_ID, REGION and GITHUB_REPO. Optional settings:
#
#   SETUP_OPENROUTER_SECRET=1  also store OPENROUTER_API_KEY in Secret Manager (prompts
#                              for the key, never echoes it) and attach it to the service
#   RUN_DEVELOPER_SCOPE=project  grant the deploy account Cloud Run Developer on the whole
#                              project instead of on the "loadly" service only (fallback
#                              if a deploy ever fails with a permission error)
#   GITHUB_BRANCH              branch allowed to deploy (default main)
#
# What it creates (re-running is safe; existing resources are kept):
#   - APIs: Cloud Run, Artifact Registry, IAM, IAM Credentials, STS, Resource Manager
#   - Artifact Registry Docker repository "loadly" with a cleanup policy that keeps the
#     two most recent images (cleanup-policy.json next to this script)
#   - loadly-runtime service account: the identity the container runs as. No roles.
#   - loadly-deployer service account, used only by GitHub Actions, with:
#       roles/run.developer          on the Cloud Run service "loadly"
#       roles/artifactregistry.writer on the repository "loadly"
#       roles/iam.serviceAccountUser on loadly-runtime only
#   - The Cloud Run service "loadly", first deployed with Google's placeholder "hello"
#     image and made public (allUsers -> roles/run.invoker). The workflow replaces
#     the image; the deploy account cannot change who may invoke the service.
#   - Workload Identity pool "loadly-github" with an OIDC provider that admits only
#     GitHub tokens from this repository (numeric repository and owner IDs, which
#     cannot be re-registered by someone else), from the deploy branch, issued to the
#     .github/workflows/cloud-run.yml workflow.

set -euo pipefail

PROJECT_ID="${1:-${PROJECT_ID:-}}"
REGION="${2:-${REGION:-us-central1}}"
GITHUB_REPO="${3:-${GITHUB_REPO:-Riwan000/Loadly}}"
GITHUB_BRANCH="${GITHUB_BRANCH:-main}"
SETUP_OPENROUTER_SECRET="${SETUP_OPENROUTER_SECRET:-0}"
RUN_DEVELOPER_SCOPE="${RUN_DEVELOPER_SCOPE:-service}"

readonly SERVICE="loadly"
readonly AR_REPOSITORY="loadly"
readonly RUNTIME_SA_NAME="loadly-runtime"
readonly DEPLOY_SA_NAME="loadly-deployer"
readonly POOL_ID="loadly-github"
readonly PROVIDER_ID="loadly-repo"
readonly WORKFLOW_FILE=".github/workflows/cloud-run.yml"
readonly SECRET_NAME="openrouter-api-key"
readonly PLACEHOLDER_IMAGE="us-docker.pkg.dev/cloudrun/container/hello"
readonly GITHUB_OIDC_ISSUER="https://token.actions.githubusercontent.com"
readonly RETRY_ATTEMPTS=6
readonly RETRY_DELAY_SECONDS=10

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly CLEANUP_POLICY_FILE="${SCRIPT_DIR}/cleanup-policy.json"

log() { printf '\n==> %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# IAM changes on a just-created service account can fail until it has propagated.
retry() {
  local attempt
  for attempt in $(seq 1 "$RETRY_ATTEMPTS"); do
    if "$@"; then return 0; fi
    if [ "$attempt" -lt "$RETRY_ATTEMPTS" ]; then
      echo "   (attempt ${attempt} failed, retrying in ${RETRY_DELAY_SECONDS}s)"
      sleep "$RETRY_DELAY_SECONDS"
    fi
  done
  return 1
}

# --- Validate inputs (they end up in IAM bindings and a CEL condition) -------------
[ -n "$PROJECT_ID" ] || die "usage: bash $0 PROJECT_ID [REGION] [GITHUB_REPO]"
[[ "$PROJECT_ID" =~ ^[a-z][a-z0-9-]{4,28}[a-z0-9]$ ]] || die "invalid PROJECT_ID: $PROJECT_ID"
[[ "$REGION" =~ ^[a-z]+-[a-z]+[0-9]+$ ]] || die "invalid REGION: $REGION"
[[ "$GITHUB_REPO" =~ ^[A-Za-z0-9-]+/[A-Za-z0-9._-]+$ ]] || die "invalid GITHUB_REPO (owner/name): $GITHUB_REPO"
[[ "$GITHUB_BRANCH" =~ ^[A-Za-z0-9._/-]+$ ]] || die "invalid GITHUB_BRANCH: $GITHUB_BRANCH"
[[ "$RUN_DEVELOPER_SCOPE" =~ ^(service|project)$ ]] || die "RUN_DEVELOPER_SCOPE must be service or project"
[ -f "$CLEANUP_POLICY_FILE" ] || die "missing $CLEANUP_POLICY_FILE"
command -v gcloud > /dev/null || die "gcloud not found (run this in Cloud Shell)"
command -v curl > /dev/null || die "curl not found"
command -v python3 > /dev/null || die "python3 not found"

RUNTIME_SA="${RUNTIME_SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
DEPLOY_SA="${DEPLOY_SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

# --- GitHub repository identity ------------------------------------------------------
log "Looking up numeric IDs for github.com/${GITHUB_REPO}"
GITHUB_META="$(curl -fsSL -H 'Accept: application/vnd.github+json' "https://api.github.com/repos/${GITHUB_REPO}")" \
  || die "could not read https://api.github.com/repos/${GITHUB_REPO} (is the repository public?)"
read -r GITHUB_REPO_ID GITHUB_OWNER_ID GITHUB_FULL_NAME < <(
  printf '%s' "$GITHUB_META" | python3 -c '
import json, sys
meta = json.load(sys.stdin)
print(meta["id"], meta["owner"]["id"], meta["full_name"])
'
)
[[ "$GITHUB_REPO_ID" =~ ^[0-9]+$ && "$GITHUB_OWNER_ID" =~ ^[0-9]+$ ]] || die "unexpected GitHub API response"
[[ "$GITHUB_FULL_NAME" =~ ^[A-Za-z0-9-]+/[A-Za-z0-9._-]+$ ]] || die "unexpected repository name: $GITHUB_FULL_NAME"
echo "   ${GITHUB_FULL_NAME}: repository_id=${GITHUB_REPO_ID}, repository_owner_id=${GITHUB_OWNER_ID}"

# --- APIs ----------------------------------------------------------------------------
log "Enabling APIs in ${PROJECT_ID}"
gcloud services enable \
  run.googleapis.com \
  artifactregistry.googleapis.com \
  iam.googleapis.com \
  iamcredentials.googleapis.com \
  sts.googleapis.com \
  cloudresourcemanager.googleapis.com \
  --project "$PROJECT_ID"

PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format 'value(projectNumber)')"
[[ "$PROJECT_NUMBER" =~ ^[0-9]+$ ]] || die "could not read the project number"

# --- Artifact Registry ---------------------------------------------------------------
log "Artifact Registry repository ${AR_REPOSITORY} (${REGION})"
if gcloud artifacts repositories describe "$AR_REPOSITORY" --project "$PROJECT_ID" --location "$REGION" > /dev/null 2>&1; then
  echo "   already exists"
else
  gcloud artifacts repositories create "$AR_REPOSITORY" \
    --project "$PROJECT_ID" \
    --location "$REGION" \
    --repository-format docker \
    --description "Loadly container images (deployed by GitHub Actions)"
fi
gcloud artifacts repositories set-cleanup-policies "$AR_REPOSITORY" \
  --project "$PROJECT_ID" \
  --location "$REGION" \
  --policy "$CLEANUP_POLICY_FILE" \
  --no-dry-run

# --- Service accounts ----------------------------------------------------------------
ensure_service_account() {
  local name="$1" display_name="$2"
  if gcloud iam service-accounts describe "${name}@${PROJECT_ID}.iam.gserviceaccount.com" --project "$PROJECT_ID" > /dev/null 2>&1; then
    echo "   ${name} already exists"
  else
    gcloud iam service-accounts create "$name" --project "$PROJECT_ID" --display-name "$display_name"
  fi
}

log "Service accounts"
ensure_service_account "$RUNTIME_SA_NAME" "Loadly Cloud Run runtime (no roles)"
ensure_service_account "$DEPLOY_SA_NAME" "Loadly GitHub Actions deployer"

log "Deploy account: Artifact Registry writer on ${AR_REPOSITORY} only"
retry gcloud artifacts repositories add-iam-policy-binding "$AR_REPOSITORY" \
  --project "$PROJECT_ID" \
  --location "$REGION" \
  --member "serviceAccount:${DEPLOY_SA}" \
  --role roles/artifactregistry.writer > /dev/null

log "Deploy account: may run revisions as ${RUNTIME_SA_NAME} only"
retry gcloud iam service-accounts add-iam-policy-binding "$RUNTIME_SA" \
  --project "$PROJECT_ID" \
  --member "serviceAccount:${DEPLOY_SA}" \
  --role roles/iam.serviceAccountUser \
  --condition None > /dev/null

# --- Cloud Run service ---------------------------------------------------------------
log "Cloud Run service ${SERVICE} (${REGION})"
if gcloud run services describe "$SERVICE" --project "$PROJECT_ID" --region "$REGION" > /dev/null 2>&1; then
  echo "   already exists; its image, settings and access are left unchanged"
else
  # Same resource settings as the workflow, with a placeholder image. --allow-unauthenticated
  # needs run.services.setIamPolicy, which you have and the deploy account deliberately does not.
  retry gcloud run deploy "$SERVICE" \
    --project "$PROJECT_ID" \
    --region "$REGION" \
    --image "$PLACEHOLDER_IMAGE" \
    --service-account "$RUNTIME_SA" \
    --port 8080 \
    --memory 2Gi \
    --cpu 1 \
    --min-instances 0 \
    --max-instances 1 \
    --concurrency 20 \
    --timeout 120 \
    --cpu-boost \
    --cpu-throttling \
    --allow-unauthenticated \
    --quiet
fi

if [ "$RUN_DEVELOPER_SCOPE" = "project" ]; then
  log "Deploy account: Cloud Run Developer on the whole project (RUN_DEVELOPER_SCOPE=project)"
  retry gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member "serviceAccount:${DEPLOY_SA}" \
    --role roles/run.developer \
    --condition None > /dev/null
else
  log "Deploy account: Cloud Run Developer on service ${SERVICE} only"
  retry gcloud run services add-iam-policy-binding "$SERVICE" \
    --project "$PROJECT_ID" \
    --region "$REGION" \
    --member "serviceAccount:${DEPLOY_SA}" \
    --role roles/run.developer > /dev/null
fi

# --- Workload Identity Federation ----------------------------------------------------
# Admit only tokens for this repository (immutable numeric IDs), from the deploy branch,
# issued to the Cloud Run workflow file. Pull request runs (ref refs/pull/...) and other
# workflows in the repository are rejected before any IAM binding is consulted.
ATTRIBUTE_MAPPING="google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.repository_id=assertion.repository_id,attribute.repository_owner_id=assertion.repository_owner_id,attribute.ref=assertion.ref,attribute.workflow_ref=assertion.workflow_ref"
ATTRIBUTE_CONDITION="assertion.repository_owner_id == '${GITHUB_OWNER_ID}' && assertion.repository_id == '${GITHUB_REPO_ID}' && assertion.ref == 'refs/heads/${GITHUB_BRANCH}' && assertion.workflow_ref == '${GITHUB_FULL_NAME}/${WORKFLOW_FILE}@refs/heads/${GITHUB_BRANCH}'"

log "Workload Identity pool ${POOL_ID}"
POOL_STATE="$(gcloud iam workload-identity-pools describe "$POOL_ID" --project "$PROJECT_ID" --location global --format 'value(state)' 2> /dev/null || true)"
case "$POOL_STATE" in
  ACTIVE) echo "   already exists" ;;
  DELETED) gcloud iam workload-identity-pools undelete "$POOL_ID" --project "$PROJECT_ID" --location global ;;
  *) gcloud iam workload-identity-pools create "$POOL_ID" \
       --project "$PROJECT_ID" \
       --location global \
       --display-name "GitHub Actions (Loadly)" ;;
esac

log "Workload Identity provider ${PROVIDER_ID}"
PROVIDER_STATE="$(gcloud iam workload-identity-pools providers describe "$PROVIDER_ID" --project "$PROJECT_ID" --location global --workload-identity-pool "$POOL_ID" --format 'value(state)' 2> /dev/null || true)"
if [ "$PROVIDER_STATE" = "DELETED" ]; then
  gcloud iam workload-identity-pools providers undelete "$PROVIDER_ID" \
    --project "$PROJECT_ID" --location global --workload-identity-pool "$POOL_ID"
  PROVIDER_STATE="ACTIVE"
fi
if [ "$PROVIDER_STATE" = "ACTIVE" ]; then
  # Re-apply mapping and condition so a re-run always leaves the intended restriction.
  gcloud iam workload-identity-pools providers update-oidc "$PROVIDER_ID" \
    --project "$PROJECT_ID" \
    --location global \
    --workload-identity-pool "$POOL_ID" \
    --issuer-uri "$GITHUB_OIDC_ISSUER" \
    --attribute-mapping "$ATTRIBUTE_MAPPING" \
    --attribute-condition "$ATTRIBUTE_CONDITION"
else
  gcloud iam workload-identity-pools providers create-oidc "$PROVIDER_ID" \
    --project "$PROJECT_ID" \
    --location global \
    --workload-identity-pool "$POOL_ID" \
    --display-name "github.com/${GITHUB_FULL_NAME}" \
    --issuer-uri "$GITHUB_OIDC_ISSUER" \
    --attribute-mapping "$ATTRIBUTE_MAPPING" \
    --attribute-condition "$ATTRIBUTE_CONDITION"
fi

POOL_NAME="projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL_ID}"
WIF_PROVIDER="${POOL_NAME}/providers/${PROVIDER_ID}"

log "Allowing ${GITHUB_FULL_NAME} to act as ${DEPLOY_SA_NAME}"
retry gcloud iam service-accounts add-iam-policy-binding "$DEPLOY_SA" \
  --project "$PROJECT_ID" \
  --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/${POOL_NAME}/attribute.repository_id/${GITHUB_REPO_ID}" \
  --condition None > /dev/null

# --- Optional: OpenRouter key in Secret Manager --------------------------------------
if [ "$SETUP_OPENROUTER_SECRET" = "1" ]; then
  log "Secret Manager: ${SECRET_NAME}"
  gcloud services enable secretmanager.googleapis.com --project "$PROJECT_ID"
  if ! gcloud secrets describe "$SECRET_NAME" --project "$PROJECT_ID" > /dev/null 2>&1; then
    gcloud secrets create "$SECRET_NAME" --project "$PROJECT_ID" --replication-policy automatic
  fi
  OPENROUTER_KEY=""
  read -r -s -p "Paste the OpenRouter API key (input hidden; leave empty to keep the current version): " OPENROUTER_KEY
  echo
  if [ -n "$OPENROUTER_KEY" ]; then
    printf '%s' "$OPENROUTER_KEY" | gcloud secrets versions add "$SECRET_NAME" --project "$PROJECT_ID" --data-file=- > /dev/null
    echo "   added a new secret version"
  fi
  unset OPENROUTER_KEY
  retry gcloud secrets add-iam-policy-binding "$SECRET_NAME" \
    --project "$PROJECT_ID" \
    --member "serviceAccount:${RUNTIME_SA}" \
    --role roles/secretmanager.secretAccessor > /dev/null
  gcloud run services update "$SERVICE" \
    --project "$PROJECT_ID" \
    --region "$REGION" \
    --update-secrets "OPENROUTER_API_KEY=${SECRET_NAME}:latest" \
    --quiet
fi

SERVICE_URL="$(gcloud run services describe "$SERVICE" --project "$PROJECT_ID" --region "$REGION" --format 'value(status.url)')"

cat <<EOF

============================================================================
Done. Add these GitHub Actions repository variables (not secrets) in
https://github.com/${GITHUB_FULL_NAME}/settings/variables/actions

  GCP_PROJECT_ID   = ${PROJECT_ID}
  GCP_REGION       = ${REGION}
  GCP_WIF_PROVIDER = ${WIF_PROVIDER}
  GCP_DEPLOY_SA    = ${DEPLOY_SA}

or with the GitHub CLI:

  gh variable set GCP_PROJECT_ID   --repo ${GITHUB_FULL_NAME} --body '${PROJECT_ID}'
  gh variable set GCP_REGION       --repo ${GITHUB_FULL_NAME} --body '${REGION}'
  gh variable set GCP_WIF_PROVIDER --repo ${GITHUB_FULL_NAME} --body '${WIF_PROVIDER}'
  gh variable set GCP_DEPLOY_SA    --repo ${GITHUB_FULL_NAME} --body '${DEPLOY_SA}'

Then run "Deploy to Cloud Run" from the Actions tab (IAM changes can take up to
5 minutes to propagate). Service URL: ${SERVICE_URL}
(it shows Google's placeholder page until the first deploy finishes)

Set a budget alert (needs Billing Account Administrator or Costs Manager, so it
is not automated here): Console -> Billing -> Budgets & alerts -> Create budget,
scope: project ${PROJECT_ID}, amount: 1 USD, alert thresholds 50%, 90%, 100%.
Or, with the Cloud Billing Budget API enabled:

  gcloud billing budgets create --billing-account=BILLING_ACCOUNT_ID \\
    --display-name="loadly-demo" --budget-amount=1USD \\
    --filter-projects=projects/${PROJECT_ID} \\
    --threshold-rule=percent=0.5 --threshold-rule=percent=0.9 --threshold-rule=percent=1.0

A budget only sends alerts; it does not stop spending.
============================================================================
EOF
