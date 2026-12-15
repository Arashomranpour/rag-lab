# Deploy RAG Lab to Azure Container Apps.
#   az login
#   $env:TF_VAR_api_keys = "your-admin-key:demo"   # optional: lets you ingest into the demo tenant
#   ./scripts/deploy_azure.ps1 -SubscriptionId <id> [-Tag v1] [-Location italynorth]
param(
  [Parameter(Mandatory = $true)][string]$SubscriptionId,
  [string]$Tag = (Get-Date -Format "yyyyMMddHHmm"),
  [string]$Location = "italynorth"
)
$ErrorActionPreference = "Continue"  # PS 5.1 turns native stderr into errors; check $LASTEXITCODE instead
$root = Split-Path -Parent $PSScriptRoot
$tf = Join-Path $root "infra/terraform"
$vars = @("-var", "subscription_id=$SubscriptionId", "-var", "location=$Location", "-var", "image_tag=$Tag")

terraform -chdir="$tf" init -input=false
# 1. registry and storage first, so the image has somewhere to go
terraform -chdir="$tf" apply -input=false -auto-approve @vars -var "deploy_apps=false"
if ($LASTEXITCODE -ne 0) { throw "terraform (infra) failed" }
$registry = terraform -chdir="$tf" output -raw registry

# 2. build and push the image
az acr login --name $registry.Split(".")[0]
if ($LASTEXITCODE -ne 0) { throw "acr login failed" }
docker build --build-arg EXTRAS="--extra faiss --extra embed --extra dashboard" -t "$registry/rag-lab:$Tag" $root
if ($LASTEXITCODE -ne 0) { throw "docker build failed" }
docker push "$registry/rag-lab:$Tag"
if ($LASTEXITCODE -ne 0) { throw "docker push failed" }

# 3. the container apps
terraform -chdir="$tf" apply -input=false -auto-approve @vars -var "deploy_apps=true"
if ($LASTEXITCODE -ne 0) { throw "terraform (apps) failed" }
terraform -chdir="$tf" output
