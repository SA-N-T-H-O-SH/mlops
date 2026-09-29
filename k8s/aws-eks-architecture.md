# Deploying to AWS (EKS)

## Deploy and undeploy (scripted)

Requirements: AWS CLI v2 (`aws configure` done, region set), `eksctl`, `helm`, `kubectl`, Docker running, and the base model at `LatestModel/wildlife_detector.pt`. On Windows, run these from **Git Bash** in the repo root.

```bash
./deploy/aws/deploy.sh      # ~40 min: creates everything, prints the URL + generated passwords
./deploy/aws/undeploy.sh    # ~20 min: deletes everything, then checks nothing is left billing
```

- Settings are in `deploy/aws/config.env`: region (`ap-south-1`), cluster name, Kubernetes version, database and Redis sizes, base model path.
- Both scripts can be re-run safely. If `deploy.sh` stops half way, run it again and it carries on from where it stopped.
- Generated passwords, the database password, rendered manifests and the log are in `deploy/aws/.build/` (git-ignored). `undeploy.sh` deletes that folder.
- Cost is roughly **$1–1.50 per hour** while everything exists (EKS, 4 EC2 nodes, NAT gateway, ALB, RDS, ElastiCache). **Always run `undeploy.sh` when you're done.**

What `deploy.sh` does, in order:
1. Creates the S3 bucket `wildlife-<account>-<region>`.
2. Builds the image and pushes it to ECR, in the background.
3. Creates the EKS cluster with `eksctl`, using `deploy/aws/eksctl-cluster.yaml`.
4. Creates RDS PostgreSQL and ElastiCache Redis (TLS) in the cluster's private subnets. Only the cluster's nodes can reach them.
5. Installs Helm add-ons: AWS Load Balancer Controller, metrics-server, KEDA, Cluster Autoscaler.
6. Waits for the database and Redis to be ready.
7. Registers `LatestModel/wildlife_detector.pt` as the production model in S3, and uploads `data/merged` if you have it.
8. Fills in `k8s/overlays/aws` with your account's values and generated secrets, then runs `kubectl apply -k`.
9. Waits for the pods and the load balancer, then prints the URLs and logins.

What `undeploy.sh` deletes: the ingress (so the ALB goes first), the namespace (PVCs, so the EBS volumes go too), the Helm add-ons, RDS, ElastiCache, the security group, the EKS cluster with its VPC, NAT gateway and IAM roles, the S3 bucket and all its data, and the ECR repository. It then lists anything still left.

## Target architecture

| Concern | AWS service | Where it is configured |
|---|---|---|
| Kubernetes | EKS 1.34, managed node groups `general` (2× m6i.large), `inference` (1–2× c6i.xlarge), `training` (1× m6i.xlarge) | `deploy/aws/eksctl-cluster.yaml` |
| Images | ECR `wildlife-base` | `deploy/aws/deploy.sh` (or `build-and-push.sh`) |
| Frames, alert snapshots, model registry, datasets, MLflow artifacts | S3, accessed through IRSA (no keys in the cluster) | `k8s/overlays/aws/kustomization.yaml` |
| Detections, alerts, labels, jobs, MLflow runs | RDS PostgreSQL (`wildlife` and `mlflow` databases, TLS) | `wildlife-secrets` → `DATABASE_URL`, `MLFLOW_BACKEND_STORE_URI` |
| Frame queue, alert cooldowns | ElastiCache Redis 7 with in-transit encryption | `REDIS_URL` / `REDIS_ADDRESS` in the overlay |
| Public entry point | ALB: `/ingest`, `/grafana`, `/` (HTTP; HTTPS once `CERTIFICATE_ARN` is set) | `k8s/overlays/aws/ingress.yaml` |
| Autoscaling | HPA (gateway, console), KEDA on stream backlog (workers), Cluster Autoscaler (nodes) | `k8s/base/*.yaml`, `k8s/components/keda` |
| Observability | In-cluster Prometheus (EBS gp3) and Grafana under `/grafana` | `k8s/base/monitoring.yaml`, `monitoring/` |

The node sizes fit the default quota of **16 On-Demand vCPUs** that new accounts get. Ask AWS for a higher quota before raising `maxSize`.

Scalability properties:
- **Gateway and console** are stateless and run 2–10 and 2–5 replicas behind the ALB, spread across availability zones.
- **Workers** form a consumer group on the stream. KEDA adds one replica per 10 queued frames. If a worker dies, its frames are re-delivered to another worker, and frames that keep failing go to a dead-letter queue. Alert cooldowns live in Redis, so alerts are not duplicated across workers.
- **Model updates** reach every worker through the S3 production pointer, with no restarts. Grafana shows the rollout as "Served model version per worker".
- **Trainer** runs a single replica on the tainted `training` node group, so training never competes with inference for CPU. For GPU training, switch that group to `g5.xlarge`, build the image with `TORCH_INDEX=https://download.pytorch.org/whl/cu121`, and set `TRAIN_DEVICE=0`.

## Operating it

- **Console**: `http://<alb-address>/`. **Grafana**: `http://<alb-address>/grafana/`. **Cameras** post to `http://<alb-address>/ingest` with the `X-Camera-Token` (from `deploy/aws/.build/secrets.env`) and `X-Camera-Id` headers.
- **MLflow and Prometheus are internal only**, because they have no login: `kubectl -n wildlife-mlops port-forward svc/mlflow 5000` and `kubectl -n wildlife-mlops port-forward svc/prometheus 9090`.
- **Useful commands:** `kubectl -n wildlife-mlops get pods`, `kubectl -n wildlife-mlops logs deploy/worker`, `kubectl -n wildlife-mlops get scaledobject,hpa`.
- **Model rollback**: in the console under *Models & Retraining*, promote the previous version. Workers switch within about 15 seconds.
- **For longer-lived deployments:** use HTTPS (ACM certificate plus a domain, then set `CERTIFICATE_ARN`), Multi-AZ RDS, AWS Secrets Manager with External Secrets (`k8s/overlays/aws/external-secret.example.yaml`), `alb.ingress.kubernetes.io/inbound-cidrs` or a WAF on the ingress, and Alertmanager to route the Prometheus alert rules.
