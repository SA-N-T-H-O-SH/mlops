# 🚀 Local Kubernetes Testing & Deployment Guide

This guide details how to run and test the **Wildlife Detection MLOps Platform** locally on Kubernetes using **Docker Desktop Kubernetes**, **Minikube**, or **Kind**.

---

## 📋 Prerequisites & Tools Check

Ensure you have **Docker** and **kubectl** installed on your system.

```powershell
# Verify CLI tools
docker --version
kubectl version --client
```

---

## 🛠️ Step 1: Enable Local Kubernetes Cluster

### Option A: Docker Desktop (Recommended for Windows)
1. Open **Docker Desktop**.
2. Click the ⚙️ **Settings** (Gear icon) -> **Kubernetes**.
3. Check **Enable Kubernetes** and click **Apply & restart**.
4. Confirm context is active:
   ```powershell
   kubectl config use-context docker-desktop
   kubectl get nodes
   ```

---

### Option B: Minikube
```powershell
# Start minikube
minikube start --cpus=4 --memory=8192

# Set kubectl context
kubectl config use-context minikube
```

---

### Option C: Kind (Kubernetes in Docker)
```powershell
# Create Kind cluster
kind create cluster --name wildlife-cluster

# Set context
kubectl config use-context kind-wildlife-cluster
```

---

## 🐳 Step 2: Build Application Docker Images

Build the local microservice images required by the Kubernetes deployment.

```powershell
# Build core images
docker build -t wildlife-gateway:latest -f Service/Dockerfile .
docker build -t wildlife-worker:latest -f Service/Dockerfile .
docker build -t wildlife-hitl:latest -f Service/Dockerfile .
docker build -t wildlife-mlflow:latest -f Service/Dockerfile .
```

> 💡 **For Minikube / Kind users**:
> Load the built images directly into the local node runtime:
> ```powershell
> # If using Minikube:
> minikube image load wildlife-gateway:latest wildlife-worker:latest wildlife-hitl:latest wildlife-mlflow:latest
> 
> # If using Kind:
> kind load docker-image wildlife-gateway:latest wildlife-worker:latest wildlife-hitl:latest wildlife-mlflow:latest --name wildlife-cluster
> ```

---

## 🗄️ Step 3: Deploy PostgreSQL, Redis & MinIO (Dependencies)

Before deploying the core services, spin up PostgreSQL, Redis, and MinIO in Kubernetes (or keep running via Docker Desktop).

### Deploy Database & Storage in K8s:
```powershell
# Apply dependency resources in wildlife-mlops namespace
kubectl create namespace wildlife-mlops --dry-run=client -o yaml | kubectl apply -f -

# Deploy Postgres, Redis, MinIO pods
kubectl run wildlife-db --image=postgres:15-alpine --env="POSTGRES_USER=postgres" --env="POSTGRES_PASSWORD=postgres" --env="POSTGRES_DB=wildlife" --port=5432 -n wildlife-mlops --expose
kubectl run wildlife-redis --image=redis:7-alpine --port=6379 -n wildlife-mlops --expose
kubectl run minio --image=minio/minio --env="MINIO_ROOT_USER=minioadmin" --env="MINIO_ROOT_PASSWORD=minioadmin" --port=9000 -n wildlife-mlops --command -- server /data --console-address ":9001" --expose
```

---

## 🚀 Step 4: Apply Kubernetes Manifests

Deploy all platform services, services, native HPAs, and ingress configurations via Kustomize:

```powershell
# Create the git-ignored secrets file from the template (then edit the values)
Copy-Item k8s/secrets.example.yaml k8s/secrets.yaml

# Deploy all Kubernetes manifests under k8s/ (uses standard native HPA)
kubectl apply -k k8s/
```

> 💡 **Optional: Redis Queue-Depth Scaling with KEDA**:
> If you have KEDA installed in your cluster (`helm install keda kedacore/keda --namespace keda --create-namespace`), you can apply queue depth auto-scaling:
> ```powershell
> kubectl apply -f k8s/worker-keda-scaledobject.yaml
> ```

---

## 🔍 Step 5: Verify Deployment Status

Check that all pods, services, and HPAs are running cleanly in the `wildlife-mlops` namespace:

```powershell
# Check Pods status
kubectl get pods -n wildlife-mlops

# Check Services
kubectl get svc -n wildlife-mlops

# Check Auto-Scalers (HPA)
kubectl get hpa -n wildlife-mlops
```

Expected Pod output:
```text
NAME                            READY   STATUS    RESTARTS   AGE
gateway-6d7b4c89-abc12          1/1     Running   0          30s
gateway-6d7b4c89-xyz34          1/1     Running   0          30s
hitl-service-789f567-def56      1/1     Running   0          30s
hitl-service-789f567-uvw78      1/1     Running   0          30s
mlflow-543d210-ghi89            1/1     Running   0          30s
worker-123a456-jkl01            1/1     Running   0          30s
```

---

## 🔌 Step 6: Access Services & Port Forwarding

Port-forward cluster services to your local machine to test endpoints:

```powershell
# Ingestion Gateway API (Port 8000)
kubectl port-forward svc/gateway-service 8000:8000 -n wildlife-mlops

# HITL Web Dashboard (Port 8001)
kubectl port-forward svc/hitl-service 8001:8001 -n wildlife-mlops

# MLflow UI (Port 5000)
kubectl port-forward svc/mlflow-service 5000:5000 -n wildlife-mlops
```

---

## 🧪 Step 7: Test Microservice Endpoints

In another terminal, test health checks and image ingestion:

```powershell
# 1. Gateway Health Check
curl http://localhost:8000/health

# 2. HITL Service Health Check
curl http://localhost:8001/health

# 3. Test Frame Ingestion API
curl -X POST "http://localhost:8000/ingest" `
     -H "X-Camera-Token: cam_secret_token_default" `
     -F "file=@data/test/images/-123_jpg.rf.0a8c89dd9cbf905f70749c641b251cd8.jpg"
```

---

## 🧹 Step 8: Cleanup / Teardown

To remove all deployed Kubernetes resources:

```powershell
# Delete all resources created by kustomize
kubectl delete -k k8s/

# Delete namespace
kubectl delete namespace wildlife-mlops
```
