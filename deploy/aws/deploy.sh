#!/usr/bin/env bash
# Deploy the whole wildlife platform to AWS (EKS + RDS + ElastiCache + S3 + ECR + ALB).
#   ./deploy/aws/deploy.sh          (Git Bash, from the repo root; ~35-45 minutes)
# Safe to re-run: every step skips what already exists. Tear everything down with undeploy.sh.
# Settings: deploy/aws/config.env. Generated files (passwords, rendered manifests): deploy/aws/.build/
set -euo pipefail
cd "$(dirname "$0")/../.."
source deploy/aws/config.env

# winget installs eksctl / helm outside Git Bash's PATH
for d in "/c/Program Files/Amazon/AWSCLIV2" \
         /c/Users/*/AppData/Local/Microsoft/WinGet/Packages/eksctl.eksctl_*/ \
         /c/Users/*/AppData/Local/Microsoft/WinGet/Packages/Helm.Helm_*/windows-amd64/; do
  [ -d "$d" ] && PATH="$PATH:$d"
done
export AWS_DEFAULT_REGION="$REGION" AWS_PAGER=""

log() { printf '\n\033[1;33m==> %s\033[0m\n' "$*"; }
for tool in aws eksctl helm kubectl docker openssl; do
  command -v "$tool" >/dev/null || { echo "Missing tool: $tool"; exit 1; }
done

ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
BUCKET=${BUCKET:-wildlife-$ACCOUNT_ID-$REGION}
REGISTRY="$ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com"
REPO=wildlife-base
BUILD=deploy/aws/.build
mkdir -p "$BUILD"
log "Account $ACCOUNT_ID | region $REGION | cluster $CLUSTER | bucket $BUCKET"

[ -f "$BASE_MODEL" ] || { echo "Base model $BASE_MODEL not found"; exit 1; }

# ---- 1. S3 bucket --------------------------------------------------------------------------
log "1/9 S3 bucket"
if ! aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
  aws s3api create-bucket --bucket "$BUCKET" --create-bucket-configuration LocationConstraint="$REGION" >/dev/null
  aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
    BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
  aws s3api put-bucket-tagging --bucket "$BUCKET" --tagging 'TagSet=[{Key=project,Value=wildlife-mlops}]'
fi

# ---- 2. Image -> ECR (in the background while the cluster is created) ----------------------
log "2/9 Container image -> ECR (background)"
aws ecr describe-repositories --repository-names "$REPO" >/dev/null 2>&1 ||
  aws ecr create-repository --repository-name "$REPO" --image-scanning-configuration scanOnPush=true \
    --tags Key=project,Value=wildlife-mlops >/dev/null
TAG=$(date +%Y%m%d-%H%M%S)
echo "$TAG" > "$BUILD/image-tag"
(
  docker compose build >/dev/null
  aws ecr get-login-password | docker login --username AWS --password-stdin "$REGISTRY" >/dev/null
  docker tag wildlife-base:latest "$REGISTRY/$REPO:$TAG"
  docker push "$REGISTRY/$REPO:$TAG" >/dev/null
  echo ok > "$BUILD/push.done"
) > "$BUILD/push.log" 2>&1 &
PUSH_PID=$!

# ---- 3. EKS cluster --------------------------------------------------------------------------
log "3/9 EKS cluster (15-20 min)"
sed -e "s/__REGION__/$REGION/g" -e "s/__BUCKET__/$BUCKET/g" -e "s/__CLUSTER__/$CLUSTER/g" \
    -e "s/__K8S_VERSION__/$K8S_VERSION/g" deploy/aws/eksctl-cluster.yaml > "$BUILD/eksctl-cluster.yaml"
if ! eksctl get cluster --name "$CLUSTER" >/dev/null 2>&1; then
  eksctl create cluster -f "$BUILD/eksctl-cluster.yaml"
else
  # Cluster already there (re-run): create any node group / add-on from the config that is missing
  # (e.g. a first run that stopped before eksctl reached the add-on step)
  eksctl create nodegroup -f "$BUILD/eksctl-cluster.yaml"
  eksctl create addon -f "$BUILD/eksctl-cluster.yaml" 2>&1 | grep -v "already exists" || true
fi
eksctl utils write-kubeconfig --cluster "$CLUSTER" >/dev/null
VPC_ID=$(aws eks describe-cluster --name "$CLUSTER" --query cluster.resourcesVpcConfig.vpcId --output text)
CLUSTER_SG=$(aws eks describe-cluster --name "$CLUSTER" --query cluster.resourcesVpcConfig.clusterSecurityGroupId --output text)
PRIVATE_SUBNETS=$(aws ec2 describe-subnets --filters Name=vpc-id,Values="$VPC_ID" \
  Name=tag:kubernetes.io/role/internal-elb,Values=1 --query 'Subnets[].SubnetId' --output text)

# ---- 4. RDS PostgreSQL + ElastiCache Redis (created in parallel) ------------------------------
log "4/9 RDS PostgreSQL + ElastiCache Redis"
DATA_SG=$(aws ec2 describe-security-groups --filters Name=vpc-id,Values="$VPC_ID" Name=group-name,Values=wildlife-data \
  --query 'SecurityGroups[0].GroupId' --output text)
if [ "$DATA_SG" = "None" ]; then
  DATA_SG=$(aws ec2 create-security-group --group-name wildlife-data --description "RDS + Redis for wildlife EKS" \
    --vpc-id "$VPC_ID" --query GroupId --output text)
  aws ec2 authorize-security-group-ingress --group-id "$DATA_SG" --protocol tcp --port 5432 --source-group "$CLUSTER_SG" >/dev/null
  aws ec2 authorize-security-group-ingress --group-id "$DATA_SG" --protocol tcp --port 6379 --source-group "$CLUSTER_SG" >/dev/null
fi

if [ ! -f "$BUILD/db-password" ]; then openssl rand -hex 16 > "$BUILD/db-password"; fi
DB_PASSWORD=$(cat "$BUILD/db-password")

aws rds describe-db-subnet-groups --db-subnet-group-name wildlife-db >/dev/null 2>&1 ||
  aws rds create-db-subnet-group --db-subnet-group-name wildlife-db --db-subnet-group-description wildlife \
    --subnet-ids $PRIVATE_SUBNETS >/dev/null
if ! aws rds describe-db-instances --db-instance-identifier wildlife-db >/dev/null 2>&1; then
  aws rds create-db-instance --db-instance-identifier wildlife-db --engine postgres \
    --db-instance-class "$DB_INSTANCE_CLASS" --allocated-storage 20 --storage-type gp3 --storage-encrypted \
    --master-username wildlife --master-user-password "$DB_PASSWORD" --db-name wildlife \
    --db-subnet-group-name wildlife-db --vpc-security-group-ids "$DATA_SG" --no-publicly-accessible \
    --backup-retention-period 0 --no-multi-az --tags Key=project,Value=wildlife-mlops >/dev/null
fi

aws elasticache describe-cache-subnet-groups --cache-subnet-group-name wildlife-redis >/dev/null 2>&1 ||
  aws elasticache create-cache-subnet-group --cache-subnet-group-name wildlife-redis \
    --cache-subnet-group-description wildlife --subnet-ids $PRIVATE_SUBNETS >/dev/null
if ! aws elasticache describe-replication-groups --replication-group-id wildlife-redis >/dev/null 2>&1; then
  aws elasticache create-replication-group --replication-group-id wildlife-redis \
    --replication-group-description "wildlife frame queue" --engine redis --cache-node-type "$REDIS_NODE_TYPE" \
    --num-cache-clusters 1 --cache-subnet-group-name wildlife-redis --security-group-ids "$DATA_SG" \
    --transit-encryption-enabled --tags Key=project,Value=wildlife-mlops >/dev/null
fi

# ---- 5. Cluster add-ons -------------------------------------------------------------------------
log "5/9 Cluster add-ons (load balancer controller, metrics-server, KEDA, cluster autoscaler)"
helm repo add eks https://aws.github.io/eks-charts >/dev/null
helm repo add metrics-server https://kubernetes-sigs.github.io/metrics-server/ >/dev/null
helm repo add kedacore https://kedacore.github.io/charts >/dev/null
helm repo add autoscaler https://kubernetes.github.io/autoscaler >/dev/null
helm repo update >/dev/null
helm upgrade --install aws-load-balancer-controller eks/aws-load-balancer-controller -n kube-system \
  --set clusterName="$CLUSTER" --set region="$REGION" --set vpcId="$VPC_ID" \
  --set serviceAccount.create=false --set serviceAccount.name=aws-load-balancer-controller --wait >/dev/null
helm upgrade --install metrics-server metrics-server/metrics-server -n kube-system --wait >/dev/null
helm upgrade --install keda kedacore/keda -n keda --create-namespace --wait >/dev/null
helm upgrade --install cluster-autoscaler autoscaler/cluster-autoscaler -n kube-system \
  --set autoDiscovery.clusterName="$CLUSTER" --set awsRegion="$REGION" \
  --set rbac.serviceAccount.create=false --set rbac.serviceAccount.name=cluster-autoscaler >/dev/null

# ---- 6. Wait for the data stores ------------------------------------------------------------------
log "6/9 Waiting for RDS and Redis to become available (5-10 min)"
aws rds wait db-instance-available --db-instance-identifier wildlife-db
aws elasticache wait replication-group-available --replication-group-id wildlife-redis
RDS_HOST=$(aws rds describe-db-instances --db-instance-identifier wildlife-db --query 'DBInstances[0].Endpoint.Address' --output text)
REDIS_HOST=$(aws elasticache describe-replication-groups --replication-group-id wildlife-redis \
  --query 'ReplicationGroups[0].NodeGroups[0].PrimaryEndpoint.Address' --output text)

# ---- 7. Image pushed? + seed the model registry ----------------------------------------------------
log "7/9 Waiting for the image push, then registering the base model in S3"
wait "$PUSH_PID" || true
[ -f "$BUILD/push.done" ] || { echo "Image push failed:"; cat "$BUILD/push.log"; exit 1; }
rm -f "$BUILD/push.done"
IMAGE="$REGISTRY/$REPO:$(cat "$BUILD/image-tag")"
# Run the seed inside the app image with short-lived credentials from your AWS CLI profile
CREDS=$(aws configure export-credentials --format env-no-export)
MSYS_NO_PATHCONV=1 docker run --rm $(echo "$CREDS" | sed 's/^/-e /') -e AWS_REGION="$REGION" -e S3_BUCKET="$BUCKET" \
  -v "$(pwd -W 2>/dev/null || pwd)/LatestModel:/app/LatestModel:ro" wildlife-base:latest \
  python Service/upload_model_to_minio.py --if-empty "$BASE_MODEL" 2>&1 | grep -v '^\[CONFIG\]\|^\[FALLBACK\]'
if [ -d "$BASE_DATASET_DIR/train/images" ]; then
  aws s3 sync "$BASE_DATASET_DIR" "s3://$BUCKET/datasets/merged/" --only-show-errors
fi

# ---- 8. Render the aws overlay + secrets, apply ----------------------------------------------------
log "8/9 Deploying the platform"
rm -rf "$BUILD/k8s" "$BUILD/monitoring"
cp -r k8s monitoring "$BUILD/"
rm -f "$BUILD/k8s/overlays/local/secrets.env"
OVERLAY="$BUILD/k8s/overlays/aws"
COOKIE_SECURE=false
sed -i -e "s|<ACCOUNT_ID>|$ACCOUNT_ID|g" -e "s|<REGION>|$REGION|g" -e "s|<BUCKET_NAME>|$BUCKET|g" \
       -e "s|<ELASTICACHE_PRIMARY_ENDPOINT>|$REDIS_HOST|g" -e "s|<COOKIE_SECURE>|$COOKIE_SECURE|g" \
       -e "s|^\(    newName: \).*wildlife-base$|\1$REGISTRY/$REPO|" \
       -e "/newName: .*wildlife-base$/{n;s|^\(    newTag: \).*|\1$(cat "$BUILD/image-tag")|}" \
       "$OVERLAY/kustomization.yaml"
if [ -n "${CERTIFICATE_ARN:-}" ]; then
  sed -i -e "s|listen-ports: '\[{\"HTTP\": 80}\]'|listen-ports: '[{\"HTTP\": 80}, {\"HTTPS\": 443}]'\n    alb.ingress.kubernetes.io/ssl-redirect: \"443\"\n    alb.ingress.kubernetes.io/certificate-arn: $CERTIFICATE_ARN|" "$OVERLAY/ingress.yaml"
  sed -i "s|\"false\"}   # \"true\" once HTTPS is on|\"true\"}|" "$OVERLAY/kustomization.yaml"
fi

if [ ! -f "$BUILD/secrets.env" ]; then
  cat > "$BUILD/secrets.env" <<EOF
CAMERA_TOKENS=$(openssl rand -hex 16)
CONSOLE_USERNAME=admin
CONSOLE_PASSWORD=$(openssl rand -base64 12 | tr -dc 'A-Za-z0-9' | head -c 14)
CONSOLE_SESSION_SECRET=$(openssl rand -hex 32)
GRAFANA_ADMIN_PASSWORD=$(openssl rand -base64 12 | tr -dc 'A-Za-z0-9' | head -c 14)
EOF
fi
{
  cat "$BUILD/secrets.env"
  echo "DATABASE_URL=postgresql://wildlife:$DB_PASSWORD@$RDS_HOST:5432/wildlife?sslmode=require"
  echo "MLFLOW_BACKEND_STORE_URI=postgresql://wildlife:$DB_PASSWORD@$RDS_HOST:5432/mlflow?sslmode=require"
  echo "POSTGRES_EXPORTER_DSN=postgresql://wildlife:$DB_PASSWORD@$RDS_HOST:5432/wildlife?sslmode=require"
} > "$OVERLAY/secrets.env"

kubectl apply -k "$OVERLAY" >/dev/null

# ---- 9. Wait until it serves ------------------------------------------------------------------------
log "9/9 Waiting for pods and the load balancer"
for d in gateway hitl-service worker trainer mlflow grafana prometheus; do
  kubectl -n wildlife-mlops rollout status "deploy/$d" --timeout=15m
done
URL=""
for _ in $(seq 1 60); do
  URL=$(kubectl -n wildlife-mlops get ingress wildlife -o jsonpath='{.status.loadBalancer.ingress[0].hostname}' 2>/dev/null)
  [ -n "$URL" ] && break
  sleep 10
done
echo "http://$URL" > "$BUILD/url"
for _ in $(seq 1 60); do curl -sf -o /dev/null "http://$URL/health" && break; sleep 10; done

source "$BUILD/secrets.env"
cat <<EOF

=====================================================================
 Deployed. (DNS for a new load balancer can take a few more minutes)
 Console : http://$URL/            user admin / $CONSOLE_PASSWORD
 Grafana : http://$URL/grafana/    user admin / $GRAFANA_ADMIN_PASSWORD
 Ingest  : curl -X POST http://$URL/ingest -H "X-Camera-Token: $CAMERA_TOKENS" \\
                -H "X-Camera-Id: cam-01" -F "file=@some.jpg"
 MLflow  : kubectl -n wildlife-mlops port-forward svc/mlflow 5000   -> http://localhost:5000
 Tear down when finished:  ./deploy/aws/undeploy.sh
=====================================================================
EOF
