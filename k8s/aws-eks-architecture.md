# ☁️ AWS EKS Production Infrastructure Architecture Guide

This document outlines the AWS cloud infrastructure architecture, provisioning steps, and deployment procedures for running the **Wildlife Detection & Active Learning MLOps Platform** on AWS Elastic Kubernetes Service (EKS).

---

## 🏗️ Production Architecture Overview

```
                      ┌──────────────────────────────────────┐
                      │ 🌐 AWS ALB (Application Load Balancer)│
                      └──────────────────┬───────────────────┘
                                         │ Ingress Traffic
                                         ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│ ☸️ AWS EKS Cluster (VPC Subnets: Public & Private)                               │
│                                                                                 │
│   ┌───────────────────────────┐                 ┌───────────────────────────┐   │
│   │ 🌐 Ingestion Gateway Pods │                 │ 🐾 HITL Service Pods      │   │
│   │  (Auto-scaled via HPA)    │                 │  (Auto-scaled via HPA)    │   │
│   └─────────────┬─────────────┘                 └─────────────┬─────────────┘   │
│                 │ Enqueue Tasks                               │ Read/Write      │
│                 ▼                                             ▼                 │
│   ┌───────────────────────────┐                 ┌───────────────────────────┐   │
│   │ 🔴 ElastiCache Redis      │                 │ 🐘 AWS RDS PostgreSQL     │   │
│   │  (Task Queue Cluster)     │                 │  (Detection DB)           │   │
│   └─────────────┬─────────────┘                 └─────────────┬─────────────┘   │
│                 │ Queue Depth Metrics                         │                 │
│                 ▼                                             │                 │
│   ┌───────────────────────────┐                               │                 │
│   │ 🤖 Worker Pods (YOLO)     │                               │                 │
│   │  (KEDA ScaledObject)      ├───────────────────────────────┘                 │
│   └─────────────┬─────────────┘                                                 │
│                 │ Artifact Store / Images                                       │
│                 ▼                                                               │
│   ┌───────────────────────────┐                                                 │
│   │ 🧪 MLflow Tracking Server │                                                 │
│   └─────────────┬─────────────┘                                                 │
└─────────────────┼───────────────────────────────────────────────────────────────┘
                  │ S3 Object API
                  ▼
      ┌───────────────────────┐
      │ 🪣 AWS S3 Bucket      │
      │  (wildlife-images)    │
      └───────────────────────┘
```

---

## 📦 Managed AWS Services Mapping

| Component | Local Docker | AWS Production Managed Service |
| :--- | :--- | :--- |
| **Container Registry** | Local Docker Daemon | **AWS ECR** (Elastic Container Registry) |
| **K8s Engine** | Minikube / Docker K8s | **AWS EKS** (Elastic Kubernetes Service 1.28+) |
| **Relational DB** | `postgres:15-alpine` | **AWS RDS PostgreSQL** (Multi-AZ db.t4g.medium+) |
| **In-Memory Queue** | `redis:7-alpine` | **AWS ElastiCache Redis** (Cluster Mode Enabled) |
| **Object Store** | `minio/minio` | **AWS S3** (`wildlife-images` S3 Bucket) |
| **Ingress Controller**| Nginx / Port Forward | **AWS ALB Load Balancer Controller** |
| **Worker Scaling** | Manual / Docker compose | **KEDA (Kubernetes Event-driven Autoscaling)** |

---

## 🛠️ Step-by-Step Provisioning Guide

### 1. Build and Push Container Images to AWS ECR

```bash
# Set AWS variables
export AWS_REGION=us-west-2
export AWS_ACCOUNT_ID=123456789012
export ECR_URL=${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com

# Authenticate Docker to ECR
aws ecr get-login-password --region ${AWS_REGION} | docker login --username AWS --password-stdin ${ECR_URL}

# Create ECR repositories
aws ecr create-repository --repository-name wildlife-gateway --region ${AWS_REGION}
aws ecr create-repository --repository-name wildlife-worker --region ${AWS_REGION}
aws ecr create-repository --repository-name wildlife-hitl --region ${AWS_REGION}
aws ecr create-repository --repository-name wildlife-mlflow --region ${AWS_REGION}

# Build, Tag & Push
docker build -t ${ECR_URL}/wildlife-gateway:latest -f Service/Dockerfile .
docker push ${ECR_URL}/wildlife-gateway:latest

docker build -t ${ECR_URL}/wildlife-worker:latest -f Service/Dockerfile .
docker push ${ECR_URL}/wildlife-worker:latest

docker build -t ${ECR_URL}/wildlife-hitl:latest -f Service/Dockerfile .
docker push ${ECR_URL}/wildlife-hitl:latest

docker build -t ${ECR_URL}/wildlife-mlflow:latest -f Service/Dockerfile .
docker push ${ECR_URL}/wildlife-mlflow:latest
```

---

### 2. Create AWS EKS Cluster with `eksctl`

```bash
eksctl create cluster \
  --name wildlife-eks-cluster \
  --region us-west-2 \
  --nodegroup-name wildlife-nodes \
  --node-type t3.xlarge \
  --nodes 3 \
  --nodes-min 2 \
  --nodes-max 10 \
  --managed
```

---

### 3. Install KEDA (Kubernetes Event-driven Autoscaling)

KEDA enables scale-to-zero and queue-depth-based scaling for the `worker` pods.

```bash
helm repo add kedacore https://kedacore.github.io/charts
helm repo update
helm install keda kedacore/keda --namespace keda --create-namespace
```

---

### 4. Install AWS Load Balancer Controller

```bash
# Create IAM OIDC provider for EKS
eksctl utils associate-iam-oidc-provider --cluster wildlife-eks-cluster --approve

# Download IAM policy for AWS Load Balancer Controller
curl -o iam_policy.json https://raw.githubusercontent.com/kubernetes-sigs/aws-load-balancer-controller/main/docs/install/iam_policy.json

aws iam create-policy \
    --policy-name AWSLoadBalancerControllerIAMPolicy \
    --policy-document file://iam_policy.json

# Install controller using Helm
helm repo add eks https://aws.github.io/eks-charts
helm install aws-load-balancer-controller eks/aws-load-balancer-controller \
  -n kube-system \
  --set clusterName=wildlife-eks-cluster
```

---

### 5. Deploy Platform Manifests

`k8s/secrets.yaml` is git-ignored. Create it from the template before deploying:

```bash
cp k8s/secrets.example.yaml k8s/secrets.yaml   # fill in real values
```

> [!TIP]
> For production, store these values in **AWS Secrets Manager** and sync them into the cluster with the
> [External Secrets Operator](https://external-secrets.io/) (using IRSA for access). Then remove
> `secrets.yaml` from `kustomization.yaml` so no secret values ever live on disk or in git.

```bash
# Apply all resources via Kustomize
kubectl apply -k k8s/

# Verify namespace resources
kubectl get pods,svc,hpa,scaledobject -n wildlife-mlops
```

---

## 📈 Auto-Scaling Configuration Summary

### 1. Ingestion Gateway HPA (`k8s/gateway-hpa.yaml`)
- **Metric**: CPU Utilization (`> 70%`) & Memory Utilization (`> 80%`)
- **Scaling Range**: `2` min pods to `10` max pods
- **Stabilization**: Rapid scale-up (15s period), conservative scale-down (300s window).

### 2. YOLO Worker KEDA ScaledObject (`k8s/worker-keda-scaledobject.yaml`)
- **Trigger**: Redis `wildlife_ingestion_queue` list length
- **Target**: `5` queued tasks per worker pod
- **Scaling Range**: `1` min pod to `10` max pods

### 3. HITL Service HPA (`k8s/hitl-service-hpa.yaml`)
- **Metric**: CPU (`> 70%`) & Memory (`> 80%`)
- **Scaling Range**: `2` min pods to `6` max pods
