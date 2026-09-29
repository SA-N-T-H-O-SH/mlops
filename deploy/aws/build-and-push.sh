#!/usr/bin/env bash
# Build the service image, push it to ECR tagged with the git SHA, and pin that tag in the aws overlay.
#   AWS_REGION=eu-west-1 ./deploy/aws/build-and-push.sh
# GPU trainer image: TORCH_INDEX=https://download.pytorch.org/whl/cu121 ./deploy/aws/build-and-push.sh
set -euo pipefail

REGION="${AWS_REGION:?set AWS_REGION}"
ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
REPO="wildlife-base"
REGISTRY="${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com"
TAG="$(git rev-parse --short HEAD)$(git diff --quiet || echo -dirty)"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cpu}"

aws ecr describe-repositories --repository-names "$REPO" --region "$REGION" >/dev/null 2>&1 ||
  aws ecr create-repository --repository-name "$REPO" --region "$REGION" \
    --image-scanning-configuration scanOnPush=true --image-tag-mutability IMMUTABLE >/dev/null

aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$REGISTRY"

docker build -f Service/Dockerfile --build-arg TORCH_INDEX="$TORCH_INDEX" -t "$REGISTRY/$REPO:$TAG" .
docker push "$REGISTRY/$REPO:$TAG"

# Point the aws overlay at the pushed image (standalone kustomize if installed, otherwise edit in place)
if command -v kustomize >/dev/null; then
  (cd k8s/overlays/aws && kustomize edit set image "wildlife-base=$REGISTRY/$REPO:$TAG")
else
  sed -i -e "s|^\(    newName: \).*wildlife-base$|\1$REGISTRY/$REPO|" \
         -e "/newName: .*wildlife-base$/{n;s|^\(    newTag: \).*|\1$TAG|}" k8s/overlays/aws/kustomization.yaml
fi
echo "Pushed $REGISTRY/$REPO:$TAG and updated k8s/overlays/aws/kustomization.yaml"
echo "Deploy with: kubectl apply -k k8s/overlays/aws"
