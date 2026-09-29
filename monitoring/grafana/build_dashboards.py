"""
Generates the Grafana dashboards in monitoring/grafana/dashboards/ (committed JSON, provisioned
into Grafana by docker-compose and by the Kubernetes monitoring kustomization).

    python monitoring/grafana/build_dashboards.py

Edit the panels here rather than in the JSON so the three dashboards stay consistent.
Metric sources: gateway (Service/app.py), worker (Service/worker.py), trainer (Service/trainer.py),
console (Service/hitl_app.py), redis-exporter, postgres-exporter, process_* runtime metrics.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "dashboards"
DS = {"type": "prometheus", "uid": "prometheus"}


class Board:
    def __init__(self, uid, title, description, tags, variables=None):
        self.uid, self.title, self.description, self.tags = uid, title, description, tags
        self.variables = variables or []
        self.panels, self.y, self.x, self.row_h = [], 0, 0, 0
        self._id = 0

    def _next_id(self):
        self._id += 1
        return self._id

    def row(self, title):
        self._newline()
        self.panels.append({"type": "row", "title": title, "id": self._next_id(), "collapsed": False,
                            "gridPos": {"h": 1, "w": 24, "x": 0, "y": self.y}, "panels": []})
        self.y += 1

    def _newline(self):
        if self.x:
            self.y += self.row_h
            self.x, self.row_h = 0, 0

    def _place(self, w, h):
        if self.x + w > 24:
            self._newline()
        pos = {"h": h, "w": w, "x": self.x, "y": self.y}
        self.x += w
        self.row_h = max(self.row_h, h)
        return pos

    def add(self, panel_type, title, targets, w=8, h=8, unit=None, description="", thresholds=None,
            options=None, min_=None, max_=None, decimals=None, overrides=None, custom=None):
        defaults = {}
        if unit:
            defaults["unit"] = unit
        if min_ is not None:
            defaults["min"] = min_
        if max_ is not None:
            defaults["max"] = max_
        if decimals is not None:
            defaults["decimals"] = decimals
        if thresholds:
            defaults["thresholds"] = {"mode": "absolute", "steps": [
                {"color": c, "value": v} for v, c in thresholds]}
            defaults["color"] = {"mode": "thresholds"}
        if custom:
            defaults["custom"] = custom
        self.panels.append({
            "type": panel_type, "title": title, "description": description, "id": self._next_id(),
            "datasource": DS, "gridPos": self._place(w, h),
            "targets": [{"datasource": DS, "refId": chr(65 + i), "expr": expr, "legendFormat": legend,
                         **({"format": "heatmap"} if panel_type == "heatmap" else {})}
                        for i, (expr, legend) in enumerate(targets)],
            "fieldConfig": {"defaults": defaults, "overrides": overrides or []},
            "options": options or {},
        })

    def stat(self, title, expr, unit=None, thresholds=None, w=4, h=4, description="", decimals=None):
        self.add("stat", title, [(expr, "")], w=w, h=h, unit=unit, thresholds=thresholds or [(None, "blue")],
                 description=description, decimals=decimals,
                 options={"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "background",
                          "graphMode": "area", "textMode": "auto"})

    def ts(self, title, targets, unit=None, w=12, h=8, description="", stack=False, min_=None, max_=None):
        custom = {"lineWidth": 2, "fillOpacity": 25 if stack else 8, "showPoints": "never",
                  "stacking": {"mode": "normal" if stack else "none"}}
        self.add("timeseries", title, targets, w=w, h=h, unit=unit, description=description, custom=custom,
                 min_=min_, max_=max_,
                 options={"legend": {"displayMode": "list", "placement": "bottom"},
                          "tooltip": {"mode": "multi", "sort": "desc"}})

    def bars(self, title, targets, unit=None, w=8, h=8, description="", min_=None, max_=None, thresholds=None):
        self.add("bargauge", title, targets, w=w, h=h, unit=unit, description=description, min_=min_, max_=max_,
                 thresholds=thresholds,
                 options={"orientation": "horizontal", "displayMode": "gradient",
                          "reduceOptions": {"calcs": ["lastNotNull"]}})

    def heatmap(self, title, expr, w=12, h=8, description="", unit=None):
        self.add("heatmap", title, [(expr, "{{le}}")], w=w, h=h, description=description,
                 options={"calculate": False, "yAxis": {"unit": unit or "short"},
                          "color": {"scheme": "Oranges", "mode": "scheme"}, "cellGap": 1})

    def write(self):
        self._newline()
        dashboard = {
            "uid": self.uid, "title": self.title, "description": self.description, "tags": self.tags,
            "timezone": "browser", "schemaVersion": 39, "version": 1, "editable": True,
            "refresh": "30s", "time": {"from": "now-1h", "to": "now"},
            "templating": {"list": self.variables}, "annotations": {"list": []},
            "links": [{"title": "Wildlife dashboards", "type": "dashboards", "tags": ["wildlife"], "asDropdown": True}],
            "panels": self.panels,
        }
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"{self.uid.replace('wildlife-', '').replace('-', '_')}.json"
        path.write_text(json.dumps(dashboard, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path.relative_to(OUT.parent.parent.parent)} ({len(self.panels)} panels)")


def q(p, metric, window="5m", by="le"):
    return f"histogram_quantile({p}, sum by ({by}) (rate({metric}_bucket[{window}])))"


PCT_GOOD = [(None, "red"), (0.6, "orange"), (0.8, "green")]
ERR = [(None, "green"), (1, "orange"), (5, "red")]


def system_operations():
    b = Board("wildlife-system-operations", "Wildlife · System & Operations",
              "Throughput, latency, errors, queue health and resource usage of every service.",
              ["wildlife", "devops"])
    b.row("Overview")
    # Totals over the time range picked in Grafana (top right): what most people look for first
    b.stat("Frames ingested (time range)", 'round(sum(increase(frames_ingested_total{status="200"}[$__range])))',
           "short", description="Frames accepted by the gateway in the selected time range")
    b.stat("Frames processed (time range)", 'round(sum(increase(frames_processed_total{status="success"}[$__range])))',
           "short", description="Frames the workers finished in the selected time range")
    b.stat("Alerts raised (time range)", 'round(sum(increase(wildlife_alerts_raised_total[$__range])))', "short")
    b.stat("Ingest rate", 'sum(rate(frames_ingested_total{status="200"}[1m]))', "fps")
    b.stat("Processing rate", 'sum(rate(frames_processed_total{status="success"}[1m]))', "fps")
    b.stat("Queue backlog", "max(redis_queue_length)", "short", [(None, "green"), (100, "orange"), (1000, "red")])
    b.stat("Ingest error rate", '100 * sum(rate(frames_ingested_total{status!="200"}[5m])) / '
           'clamp_min(sum(rate(frames_ingested_total[5m])), 1e-9)', "percent", ERR)
    b.stat("Worker error rate", '100 * sum(rate(frames_processed_total{status!="success"}[5m])) / '
           'clamp_min(sum(rate(frames_processed_total[5m])), 1e-9)', "percent", ERR)
    b.stat("Inference p95", q(0.95, "model_inference_latency_seconds"), "s", [(None, "green"), (0.5, "orange"), (1, "red")])
    b.stat("End-to-end p95", q(0.95, "frame_end_to_end_latency_seconds"), "s", [(None, "green"), (10, "orange"), (60, "red")],
           description="Camera upload to detections stored (includes queue wait)")
    b.stat("Workers up", 'count(up{job="worker"} == 1)', "short", [(None, "red"), (1, "green")])
    b.stat("Gateways up", 'count(up{job="gateway"} == 1)', "short", [(None, "red"), (1, "green")])
    b.stat("Dead-letter frames", "max(queue_dead_letter_frames)", "short", [(None, "green"), (1, "orange"), (50, "red")],
           description="Frames that failed STREAM_MAX_DELIVERIES times")
    b.stat("Active alerts", "max(wildlife_alerts_active)", "short", [(None, "green"), (1, "red")])
    b.stat("Alerts (24h)", "max(wildlife_alerts_last_24h)", "short")

    b.row("Traffic & errors")
    b.ts("Ingested vs processed frames", [
        ('sum(rate(frames_ingested_total{status="200"}[1m]))', "ingested"),
        ('sum(rate(frames_processed_total{status="success"}[1m]))', "processed")], "fps")
    b.ts("Ingest responses by status", [("sum by (status) (rate(frames_ingested_total[1m]))", "{{status}}")], "reqps",
         stack=True)
    b.ts("Worker outcomes (non-success)", [('sum by (status) (rate(frames_processed_total{status!="success"}[5m]))',
                                            "{{status}}")], "fps", stack=True)
    b.ts("Rejected frames by reason", [("sum by (reason) (rate(ingest_rejected_frames_total[5m]))", "{{reason}}")],
         "fps", stack=True)

    b.row("Latency")
    b.ts("Ingest latency", [(q(p, "ingest_latency_seconds"), f"p{int(p * 100)}") for p in (0.5, 0.95, 0.99)], "s", w=8)
    b.ts("Inference latency", [(q(p, "model_inference_latency_seconds"), f"p{int(p * 100)}") for p in (0.5, 0.95, 0.99)],
         "s", w=8)
    b.ts("End-to-end latency", [(q(p, "frame_end_to_end_latency_seconds"), f"p{int(p * 100)}") for p in (0.5, 0.95, 0.99)],
         "s", w=8)

    b.row("Queue & scaling")
    b.ts("Stream backlog / in-flight", [("max(redis_queue_length)", "backlog"), ("max(queue_pending_frames)", "in flight"),
                                        ("max(queue_dead_letter_frames)", "dead letter")], "short", w=8)
    b.ts("Replicas", [('count by (job) (up{job=~"gateway|worker|hitl-service|trainer"} == 1)', "{{job}}"),
                      ("max(queue_consumers)", "stream consumers")], "short", w=8)
    b.ts("Worker utilisation", [("avg_over_time(worker_busy[1m])", "{{instance}}")], "percentunit", w=8, min_=0, max_=1,
         description="Share of time each worker spends processing frames. Near 100% everywhere = scale out.")
    b.ts("Reclaimed frames (worker crashes)", [("sum(rate(frames_reclaimed_total[5m]))", "reclaimed")], "fps", w=8)
    b.ts("Model hot reloads", [("sum by (result) (increase(model_reloads_total[15m]))", "{{result}}")], "short", w=8)
    b.bars("Served model version per worker", [("count by (version) (served_model_info)", "{{version}}")], "short", w=8,
           description="During a rollout both versions appear until every worker reloaded")

    b.row("Resources")
    b.ts("CPU usage", [("sum by (job, instance) (rate(process_cpu_seconds_total[1m]))", "{{job}} {{instance}}")], "cores")
    b.ts("Memory (RSS)", [("sum by (job, instance) (process_resident_memory_bytes)", "{{job}} {{instance}}")], "bytes")
    b.ts("GPU utilisation", [("worker_gpu_utilization_percent", "{{instance}}")], "percent", w=8, min_=0, max_=100,
         description="Only reported by workers running on GPU nodes")
    b.ts("GPU memory", [("worker_gpu_memory_used_bytes", "{{instance}}")], "bytes", w=8)
    b.ts("Open file descriptors", [("process_open_fds", "{{job}} {{instance}}")], "short", w=8)
    b.ts("Redis memory", [("redis_memory_used_bytes", "used"), ("redis_memory_max_bytes", "max")], "bytes", w=8)
    b.ts("Redis clients / ops", [("redis_connected_clients", "clients"),
                                 ("rate(redis_commands_processed_total[1m])", "commands/s")], "short", w=8)
    b.ts("PostgreSQL connections", [("sum by (state) (pg_stat_activity_count)", "{{state}}")], "short", w=8)
    b.ts("Scrape targets up", [("up", "{{job}} {{instance}}")], "short", w=24, h=6, min_=0, max_=1)
    b.write()


def model_performance():
    version_var = {"name": "version", "label": "Model version", "type": "query", "datasource": DS,
                   "query": {"query": "label_values(model_online_metric, model_version)", "refId": "v"},
                   "refresh": 2, "includeAll": True, "multi": True, "current": {"text": "All", "value": "$__all"}}
    b = Board("wildlife-model-performance", "Wildlife · Model Performance & Drift",
              "Live quality against human ground truth, offline validation, retraining and prediction drift.",
              ["wildlife", "mlops"], [version_var])
    b.row("Live quality (predictions vs. human ground truth)")
    for metric in ("precision", "recall", "f1", "accuracy"):
        b.stat(f"Online {metric}", f'max(model_online_metric{{metric="{metric}", model_version=~"$version"}})',
               "percentunit", PCT_GOOD, w=4, decimals=1,
               description="From frames reviewed in the console over EVAL_WINDOW_HOURS. "
                           "Accuracy = TP/(TP+FP+FN) (object detection has no true negatives).")
    b.stat("Boxes judged", 'sum(max by (metric) (model_online_metric{metric=~"tp|fp|fn", model_version=~"$version"}))',
           "short", w=4)
    b.stat("Labels since retrain", "max(hitl_labels_since_retrain)", "short", w=4)
    b.ts("Online precision / recall / F1 by version",
         [('max by (model_version, metric) (model_online_metric{metric=~"precision|recall|f1", model_version=~"$version"})',
           "{{model_version}} {{metric}}")], "percentunit", min_=0, max_=1)
    b.bars("F1 by species (production model)", [('max by (species) (model_online_species_metric{metric="f1"})',
                                                  "{{species}}")], "percentunit", w=6, h=8, min_=0, max_=1,
           thresholds=PCT_GOOD)
    b.bars("TP / FP / FN", [('max by (metric) (model_online_metric{metric=~"tp|fp|fn", model_version=~"$version"})',
                             "{{metric}}")], "short", w=6, h=8)

    b.row("Offline validation & retraining")
    for metric in ("mAP50", "mAP50_95", "precision", "recall"):
        b.stat(f"Production {metric}", f'max(production_model_offline_metric{{metric="{metric}"}})', "percentunit",
               PCT_GOOD, w=3, decimals=1, description="Validation metrics stored in the model registry")
    b.stat("Retrain running", "max(retrain_job_running)", "short", [(None, "green"), (1, "blue")], w=3)
    b.stat("Jobs queued", 'max(retrain_jobs_active{status="queued"})', "short", w=3)
    b.stat("Last training time", "max(retrain_last_duration_seconds)", "s", w=3)
    b.stat("Production version", "max by (version) (production_model_info)", "short", w=3,
           description="Shown as the series name")
    b.bars("Last retrain: candidate vs production mAP50",
           [('max(retrain_last_candidate_metric{metric="mAP50"})', "candidate"),
            ('max(retrain_last_baseline_metric{metric="mAP50"})', "production (baseline)")], "percentunit", w=8,
           min_=0, max_=1)
    b.ts("Retraining jobs (7d)", [("sum by (status, trigger) (increase(retrain_jobs_total[7d]))", "{{trigger}} {{status}}")],
         "short", w=8)
    b.ts("Auto-retrain triggers", [("sum by (reason) (increase(retrain_auto_triggers_total[1d]))", "{{reason}}")],
         "short", w=8)

    b.row("Prediction drift")
    b.ts("Species share of detections", [
        ("sum by (species) (rate(detections_by_species_total[15m])) / ignoring(species) group_left "
         "sum(rate(detections_by_species_total[15m]))", "{{species}}")], "percentunit", stack=True, min_=0, max_=1,
         description="A sudden change in the mix (new dominant class, class disappearing) signals data or concept drift")
    b.ts("Mean confidence vs. yesterday", [
        ("sum(rate(detection_confidence_sum[15m])) / sum(rate(detection_confidence_count[15m]))", "now"),
        ("sum(rate(detection_confidence_sum[15m] offset 1d)) / sum(rate(detection_confidence_count[15m] offset 1d))",
         "same time yesterday")], "percentunit", min_=0, max_=1)
    b.heatmap("Confidence distribution", "sum by (le) (increase(detection_confidence_bucket[5m]))",
              description="Mass moving towards the threshold = the model is getting less sure")
    b.ts("Uncertain detections share", [
        ("sum(rate(uncertain_detections_total[15m])) / clamp_min(sum(rate(detection_confidence_count[15m])), 1e-9)",
         "uncertain (review range)")], "percentunit", min_=0)
    b.ts("Detections per frame", [
        ("sum(rate(detections_per_frame_sum[15m])) / clamp_min(sum(rate(detections_per_frame_count[15m])), 1e-9)",
         "avg boxes / frame")], "short", w=8)
    b.ts("Alerts raised by species", [("sum by (species) (increase(wildlife_alerts_raised_total[15m]))", "{{species}}")],
         "short", w=8, stack=True)
    b.ts("Review backlog & labelling", [("max(uncertain_events_pending)", "frames waiting for review"),
                                        ("sum(increase(human_annotations_total[1h]))", "labels / hour")], "short", w=8)
    b.write()


def data_quality():
    b = Board("wildlife-data-quality", "Wildlife · Data Quality",
              "Input validation, missing values, categorical changes and numerical stability of frames and predictions.",
              ["wildlife", "mlops", "data-quality"])
    b.row("Overview (last hour)")
    b.stat("Frames with issues", '100 * sum(increase(data_quality_issues_total[1h])) / '
           'clamp_min(sum(increase(frames_processed_total[1h])), 1)', "percent", ERR)
    b.stat("Undecodable frames", 'sum(increase(data_quality_issues_total{check="decode_failed"}[1h]))', "short",
           [(None, "green"), (1, "orange"), (20, "red")])
    b.stat("Blank / covered lens", 'sum(increase(data_quality_issues_total{check="blank_frame"}[1h]))', "short",
           [(None, "green"), (1, "orange"), (20, "red")])
    b.stat("NaN / Inf predictions", 'sum(increase(invalid_predictions_total{field="nan_or_inf"}[1h]))', "short",
           [(None, "green"), (1, "red")])
    b.stat("Missing camera id", 'sum(increase(ingest_missing_metadata_total[1h]))', "short",
           [(None, "green"), (1, "orange")])
    b.stat("Resolution changes", 'sum(increase(data_quality_issues_total{check="resolution_changed"}[1h]))', "short",
           [(None, "green"), (1, "orange")])

    b.row("Missing & invalid inputs")
    b.ts("Data quality issues by check", [("sum by (check) (rate(data_quality_issues_total[5m]))", "{{check}}")],
         "fps", stack=True)
    b.ts("Rejected at ingestion", [("sum by (reason) (rate(ingest_rejected_frames_total[5m]))", "{{reason}}"),
                                   ("sum by (field) (rate(ingest_missing_metadata_total[5m]))", "missing {{field}}")],
         "fps", stack=True)

    b.row("Categorical changes")
    b.ts("Frame resolution mix", [("sum by (resolution) (rate(frame_resolution_total[15m]))", "{{resolution}}")], "fps",
         stack=True, description="A new resolution usually means a camera was replaced or reconfigured")
    b.ts("Unknown / unexpected classes", [('sum(rate(invalid_predictions_total{field="unknown_class"}[5m]))',
                                           "unknown class id")], "fps")

    b.row("Numerical stability")
    b.ts("Invalid predictions by type", [("sum by (field) (rate(invalid_predictions_total[5m]))", "{{field}}")],
         "fps", stack=True, description="NaN/Inf values, confidences outside [0,1], degenerate boxes")
    b.ts("Mean brightness vs. yesterday", [
        ("sum(rate(frame_brightness_sum[15m])) / clamp_min(sum(rate(frame_brightness_count[15m])), 1e-9)", "now"),
        ("sum(rate(frame_brightness_sum[15m] offset 1d)) / clamp_min(sum(rate(frame_brightness_count[15m] offset 1d)), 1e-9)",
         "yesterday")], "short", min_=0, max_=255)
    b.heatmap("Brightness distribution", "sum by (le) (increase(frame_brightness_bucket[5m]))")
    b.heatmap("Contrast distribution", "sum by (le) (increase(frame_contrast_bucket[5m]))",
              description="Very low contrast = blank frame, fog, or covered lens")
    b.ts("Frame size", [(q(p, "ingest_frame_bytes"), f"p{int(p * 100)}") for p in (0.5, 0.95)], "bytes")
    b.ts("Dead-letter frames", [("max(queue_dead_letter_frames)", "dead letter")], "short")
    b.write()


if __name__ == "__main__":
    system_operations()
    model_performance()
    data_quality()
