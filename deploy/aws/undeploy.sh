#!/usr/bin/env bash
# Delete EVERYTHING deploy.sh created, so nothing keeps billing:
#   load balancer, EBS volumes, add-ons, RDS, ElastiCache, security group, EKS cluster + VPC + NAT,
#   S3 bucket (all frames, alerts, models), ECR repository.
#   ./deploy/aws/undeploy.sh            (~20-25 minutes; safe to re-run)
set -uo pipefail
cd "$(dirname "$0")/../.."
source deploy/aws/config.env

for d in "/c/Program Files/Amazon/AWSCLIV2" \
         /c/Users/*/AppData/Local/Microsoft/WinGet/Packages/eksctl.eksctl_*/ \
         /c/Users/*/AppData/Local/Microsoft/WinGet/Packages/Helm.Helm_*/windows-amd64/; do
  [ -d "$d" ] && PATH="$PATH:$d"
done
export AWS_DEFAULT_REGION="$REGION" AWS_PAGER=""
log() { printf '\n\033[1;33m==> %s\033[0m\n' "$*"; }

ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text) || exit 1
BUCKET=${BUCKET:-wildlife-$ACCOUNT_ID-$REGION}
BUILD=deploy/aws/.build

if [ "${1:-}" != "--yes" ]; then
  echo "This permanently deletes the '$CLUSTER' cluster, the wildlife-db database, the wildlife-redis cache,"
  read -r -p "and ALL data in s3://$BUCKET in $REGION. Type 'delete' to continue: " answer
  [ "$answer" = "delete" ] || { echo "Aborted."; exit 1; }
fi

CLUSTER_EXISTS=false
eksctl get cluster --name "$CLUSTER" >/dev/null 2>&1 && CLUSTER_EXISTS=true

# ---- 1. Kubernetes resources that own AWS resources (ALB, EBS volumes) ---------------------------
if $CLUSTER_EXISTS; then
  log "1/6 Removing the app (load balancer + EBS volumes are deleted by their controllers)"
  eksctl utils write-kubeconfig --cluster "$CLUSTER" >/dev/null
  kubectl -n wildlife-mlops delete ingress --all --wait=true --timeout=5m
  kubectl delete namespace wildlife-mlops --wait=true --timeout=10m
  helm uninstall keda -n keda 2>/dev/null
  helm uninstall cluster-autoscaler -n kube-system 2>/dev/null
  helm uninstall aws-load-balancer-controller -n kube-system 2>/dev/null
fi

# ---- 2. RDS + ElastiCache (deleted in parallel) --------------------------------------------------
log "2/6 Deleting RDS and ElastiCache (5-10 min)"
aws rds delete-db-instance --db-instance-identifier wildlife-db --skip-final-snapshot \
  --delete-automated-backups >/dev/null 2>&1 && echo "  deleting wildlife-db"
aws elasticache delete-replication-group --replication-group-id wildlife-redis >/dev/null 2>&1 && echo "  deleting wildlife-redis"
aws rds wait db-instance-deleted --db-instance-identifier wildlife-db 2>/dev/null
aws elasticache wait replication-group-deleted --replication-group-id wildlife-redis 2>/dev/null
aws rds delete-db-subnet-group --db-subnet-group-name wildlife-db 2>/dev/null
aws elasticache delete-cache-subnet-group --cache-subnet-group-name wildlife-redis 2>/dev/null
SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values=wildlife-data \
  --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null)
[ -n "$SG" ] && [ "$SG" != "None" ] && aws ec2 delete-security-group --group-id "$SG" && echo "  deleted security group $SG"

# ---- 3. EKS cluster (node groups, VPC, NAT gateway, IAM roles) ------------------------------------
if $CLUSTER_EXISTS; then
  log "3/6 Deleting the EKS cluster, nodes and VPC (10-15 min)"
  eksctl delete cluster --name "$CLUSTER" --wait --disable-nodegroup-eviction
fi

# ---- 4. S3 bucket ------------------------------------------------------------------------------
log "4/6 Deleting s3://$BUCKET"
if aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
  aws s3 rm "s3://$BUCKET" --recursive --only-show-errors
  aws s3api delete-bucket --bucket "$BUCKET" && echo "  deleted"
fi

# ---- 5. ECR repository ---------------------------------------------------------------------------
log "5/6 Deleting the ECR repository"
aws ecr delete-repository --repository-name wildlife-base --force >/dev/null 2>&1 && echo "  deleted"

# ---- 6. Leftover check ---------------------------------------------------------------------------
log "6/6 Checking for anything still billing"
left=0
check() { local what=$1 out=$2; if [ -n "$out" ] && [ "$out" != "None" ]; then echo "  STILL EXISTS: $what -> $out"; left=1; fi; }
check "EKS cluster" "$(aws eks list-clusters --query "clusters[?@=='$CLUSTER']" --output text)"
check "EC2 instances" "$(aws ec2 describe-instances --filters Name=tag:eks:cluster-name,Values="$CLUSTER" \
  Name=instance-state-name,Values=pending,running,stopping,stopped --query 'Reservations[].Instances[].InstanceId' --output text)"
check "load balancers" "$(aws elbv2 describe-load-balancers --query "LoadBalancers[?contains(LoadBalancerName, 'k8s-wildlife')].LoadBalancerName" --output text)"
check "EBS volumes" "$(aws ec2 describe-volumes --filters Name=tag:KubernetesCluster,Values="$CLUSTER" --query 'Volumes[].VolumeId' --output text)"
check "NAT gateways" "$(aws ec2 describe-nat-gateways --filter Name=tag:alpha.eksctl.io/cluster-name,Values="$CLUSTER" \
  Name=state,Values=available,pending --query 'NatGateways[].NatGatewayId' --output text)"
check "RDS" "$(aws rds describe-db-instances --db-instance-identifier wildlife-db --query 'DBInstances[].DBInstanceStatus' --output text 2>/dev/null)"
check "ElastiCache" "$(aws elasticache describe-replication-groups --replication-group-id wildlife-redis --query 'ReplicationGroups[].Status' --output text 2>/dev/null)"
check "S3 bucket" "$(aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null && echo "$BUCKET")"

rm -rf "$BUILD"
if [ $left -eq 0 ]; then
  echo -e "\nEverything is deleted. Nothing from this deployment is billing anymore."
else
  echo -e "\nSome resources remain (see above). Re-run ./deploy/aws/undeploy.sh --yes, or delete them in the AWS console."
fi
