# Agent Memory & Project Guidelines

## Configuration & Fallback Logging
- **Console-Only Fallback Logging**: Whenever reading environment variables or system configurations where default fallback values are used:
  - The code MUST log/print a message directly to the **console** (stdout/stderr/where ever it will be displayed commonly) whenever a fallback value is triggered or evaluated.
  - Do NOT store or route fallback logs to log files or separate file sinks; keep them strictly visible in the terminal/console.
  - When an environment variable is found, log `[CONFIG] <VAR_NAME> = <VALUE>`.
  - When an environment variable is missing and a fallback is used, log `[FALLBACK] <VAR_NAME> not found in environment. Using default fallback value: <DEFAULT_VALUE>`.

## Future Roadmap & Planned Tasks
- **Kubernetes & AWS EKS Deployment (Auto-Scaling)**:
  - Implement Kubernetes manifests under `k8s/` (`gateway`, `worker`, `hitl-service`, `mlflow`, `ingress`, `configmap`, `secrets`, `kustomization.yaml`).
  - Configure **Auto-Scaling (HPA)** for `gateway` (CPU/Memory metrics) and **HPA / KEDA** for `worker` (`wildlife_ingestion_queue` depth scaling).
  - Include AWS production architecture setup: AWS EKS, ECR, AWS RDS (PostgreSQL), AWS ElastiCache (Redis), AWS S3, and ALB Load Balancers.
  - *Status*: Deferred until basic application features and core workflows are complete per user directive.

