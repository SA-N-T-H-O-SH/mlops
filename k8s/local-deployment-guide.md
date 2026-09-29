# Running on a local Kubernetes cluster

This uses the same manifests as AWS (`k8s/base`) with the `local` overlay. PostgreSQL, Redis and MinIO run inside the cluster, and the locally built image is used. It was written for Docker Desktop's built-in Kubernetes; kind and minikube work too if you load the image into them.

## 1. Enable Kubernetes

Docker Desktop → Settings → Kubernetes → **Enable Kubernetes** → Apply & restart. Then check it:

```powershell
kubectl config use-context docker-desktop
kubectl get nodes
```

Optional queue-depth autoscaling: install KEDA (`helm install keda kedacore/keda -n keda --create-namespace`) and add `- ../../components/keda` under `components:` in `k8s/overlays/local/kustomization.yaml`.

## 2. Build the image and create secrets

```powershell
docker compose build            # builds wildlife-base:latest
Copy-Item k8s/overlays/local/secrets.env.example k8s/overlays/local/secrets.env
# edit the passwords in secrets.env (the file is git-ignored)
```

## 3. Deploy

```powershell
kubectl apply -k k8s/overlays/local
kubectl -n wildlife-mlops get pods -w
```

Workers and the trainer restart until the model registry contains a production model. That's expected; the next step fixes it.

## 4. Seed the base model

MinIO is exposed on `localhost:9000`. Register Santhosh's 14-class model:

```powershell
$env:S3_ENDPOINT_URL="http://localhost:9000"; $env:MINIO_ACCESS_KEY="minioadmin"; $env:MINIO_SECRET_KEY="minioadmin"
python Service/upload_model_to_minio.py LatestModel/wildlife_detector.pt
# optional, for replay during retraining:
python Service/upload_model_to_minio.py --dataset data/merged
```

## 5. Use it

| URL | What |
|---|---|
| http://localhost:8001 | Console (login from `secrets.env`) |
| http://localhost:8000/ingest | Gateway |
| http://localhost:3000/grafana/ | Grafana (`admin` / `GRAFANA_ADMIN_PASSWORD`) |
| `kubectl -n wildlife-mlops port-forward svc/mlflow 5000` | MLflow |
| `kubectl -n wildlife-mlops port-forward svc/prometheus 9090` | Prometheus |

Send frames with the traffic controller: `$env:GATEWAY_URL="http://localhost:8000/ingest"; python simulator/traffic_controller.py`.

The worker HPA scales on CPU (or on queue depth with the KEDA component). To force more workers and watch them share the queue, raise the HPA minimum with `kubectl -n wildlife-mlops edit hpa worker` (`minReplicas: 3`).

## Clean up

```powershell
kubectl delete -k k8s/overlays/local
kubectl -n wildlife-mlops delete pvc --all     # also removes data volumes
```
