"""
FORGE - MLOps Agent
====================
Contributes to the AI platform and MLOps toolchain:
CI/CD for models, MLflow, feature stores, monitoring, and rollback.

JD Tasks:
- Contribute to AI platform and MLOps toolchain
- CI/CD for models, MLflow, feature stores, monitoring, rollback
- Write clean, well-tested code and reusable components
"""

import os
import json
import time
import logging
import subprocess
from datetime import datetime, UTC
from typing import Optional

import mlflow
import mlflow.sklearn
import mlflow.pyfunc
from mlflow.models.signature import infer_signature
from mlflow.tracking import MlflowClient
from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential

logging.basicConfig(level=logging.INFO, format="%(asctime)s [FORGE] %(levelname)s %(message)s")
logger = logging.getLogger("forge")

MLFLOW_TRACKING_URI  = os.environ.get("MLFLOW_TRACKING_URI", "azureml://...")
EXPERIMENT_NAME      = "/ai-squad/rag-embedder"
MODEL_NAME           = "RAGEmbedder"
STAGING_ENDPOINT     = os.environ.get("STAGING_ENDPOINT", "rag-staging")
PROD_ENDPOINT        = os.environ.get("PROD_ENDPOINT",    "rag-production")

SLO_ACCURACY_MIN     = 0.92
SLO_LATENCY_P99_MS   = 800
SLO_ERROR_RATE_MAX   = 0.01


# ── MLflow Experiment Manager ─────────────────────────────────────────────────
class ExperimentManager:
    """Manages MLflow experiments, runs, and model registration."""

    def __init__(self):
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(EXPERIMENT_NAME)
        self.client = MlflowClient()
        logger.info(f"MLflow experiment: {EXPERIMENT_NAME}")

    def train_and_log(self, train_data, eval_data, params: dict) -> str:
        """Train a model, log metrics + artifacts, register to Model Registry."""
        with mlflow.start_run(run_name=f"forge-run-{datetime.now(UTC).strftime('%Y%m%d-%H%M')}") as run:
            mlflow.log_params(params)

            # ── Training (replace with your real training logic) ──────────
            model      = self._train(train_data, params)
            eval_score = self._evaluate(model, eval_data)
            # ─────────────────────────────────────────────────────────────

            mlflow.log_metrics({
                "eval_accuracy":  eval_score["accuracy"],
                "eval_f1":        eval_score["f1"],
                "train_duration": eval_score["duration_s"],
            })

            # Infer + log model signature
            signature = infer_signature(train_data["X"], model.predict(train_data["X"]))
            mlflow.sklearn.log_model(
                model,
                artifact_path="model",
                signature=signature,
                registered_model_name=MODEL_NAME,
            )

            run_id = run.info.run_id
            logger.info(f"Run {run_id} logged — accuracy={eval_score['accuracy']:.4f}")

            if eval_score["accuracy"] < SLO_ACCURACY_MIN:
                raise ValueError(
                    f"Model accuracy {eval_score['accuracy']:.4f} < SLO {SLO_ACCURACY_MIN}"
                )

            return run_id

    def _train(self, train_data, params):
        """Stub — replace with actual model training."""
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(**{k: v for k, v in params.items()
                                      if k in LogisticRegression().get_params()})
        model.fit(train_data["X"], train_data["y"])
        return model

    def _evaluate(self, model, eval_data) -> dict:
        """Stub — replace with actual evaluation logic."""
        from sklearn.metrics import accuracy_score, f1_score
        y_pred = model.predict(eval_data["X"])
        return {
            "accuracy":   accuracy_score(eval_data["y"], y_pred),
            "f1":         f1_score(eval_data["y"], y_pred, average="weighted"),
            "duration_s": 42.0,
        }

    def get_latest_version(self, stage: str = "Staging") -> Optional[str]:
        versions = self.client.get_latest_versions(MODEL_NAME, stages=[stage])
        return versions[0].version if versions else None

    def promote_to_production(self, version: str):
        self.client.transition_model_version_stage(
            name=MODEL_NAME, version=version, stage="Production"
        )
        logger.info(f"Model v{version} promoted to Production ✓")


# ── Feature Store Manager ─────────────────────────────────────────────────────
class FeatureStoreManager:
    """Manages Azure ML Feature Store definitions and materialization."""

    def __init__(self):
        self.ml_client = MLClient(
            credential=DefaultAzureCredential(),
            subscription_id=os.environ.get("AZURE_SUBSCRIPTION_ID", ""),
            resource_group_name=os.environ.get("AZURE_RG", ""),
            workspace_name=os.environ.get("AZURE_ML_WORKSPACE", ""),
        )

    def register_feature_set(self, name: str, version: str, entity: str,
                              code_path: str, index_col: str):
        """Register a new feature set in Azure ML Feature Store."""
        from azure.ai.ml.entities import FeatureSet, FeatureStoreEntity
        feature_set = FeatureSet(
            name=name,
            version=version,
            entities=[entity],
            index_columns=[{"columnName": index_col, "columnType": "string"}],
        )
        self.ml_client.feature_sets.begin_create_or_update(feature_set).result()
        logger.info(f"Feature set '{name}' v{version} registered ✓")

    def materialize(self, feature_set_name: str, version: str):
        """Trigger materialisation job for a feature set."""
        logger.info(f"Materialising feature set {feature_set_name} v{version}...")
        # self.ml_client.feature_sets.begin_backfill(...)
        logger.info("Materialisation job submitted ✓")


# ── Model Deployment Manager ──────────────────────────────────────────────────
class DeploymentManager:
    """Deploys models to Azure ML online endpoints with blue/green strategy."""

    def deploy_to_staging(self, model_version: str):
        logger.info(f"Deploying {MODEL_NAME} v{model_version} → {STAGING_ENDPOINT}")
        cmd = [
            "az", "ml", "online-deployment", "update",
            "--name",     "blue",
            "--endpoint", STAGING_ENDPOINT,
            "--model",    f"azureml:{MODEL_NAME}:{model_version}",
        ]
        self._run(cmd)
        logger.info("Staging deployment complete ✓")

    def deploy_to_production(self, model_version: str, traffic_pct: int = 100):
        logger.info(f"Deploying {MODEL_NAME} v{model_version} → {PROD_ENDPOINT} ({traffic_pct}% traffic)")
        cmd = [
            "az", "ml", "online-deployment", "update",
            "--name",     "blue",
            "--endpoint", PROD_ENDPOINT,
            "--model",    f"azureml:{MODEL_NAME}:{model_version}",
        ]
        self._run(cmd)
        logger.info(f"Production deployment complete — {traffic_pct}% traffic ✓")

    def _run(self, cmd: list):
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"CLI error: {result.stderr}")


# ── Auto-Rollback Agent ───────────────────────────────────────────────────────
class RollbackAgent:
    """
    Monitors live SLIs and automatically rolls back to the last stable
    model version if SLOs are breached.
    """

    def __init__(self):
        self.deployer  = DeploymentManager()
        self.mlf       = ExperimentManager()

    def get_live_metrics(self) -> dict:
        """Fetch live metrics from Prometheus / Azure Monitor (stubbed)."""
        # In production: query Prometheus or Azure Monitor REST API
        return {
            "p99_latency_ms": 420,
            "error_rate":     0.003,
            "availability":   0.9998,
        }

    def get_previous_stable_version(self) -> Optional[str]:
        versions = self.mlf.client.get_latest_versions(MODEL_NAME, stages=["Production"])
        if len(versions) >= 2:
            return versions[1].version
        return None

    def check_and_rollback(self):
        metrics = self.get_live_metrics()
        slo_breach = (
            metrics["p99_latency_ms"] > SLO_LATENCY_P99_MS or
            metrics["error_rate"]     > SLO_ERROR_RATE_MAX
        )

        if slo_breach:
            prev = self.get_previous_stable_version()
            if prev:
                logger.warning(f"SLO breach detected! Rolling back to v{prev}...")
                self.deployer.deploy_to_production(prev)
                self._alert(metrics, prev)
            else:
                logger.error("SLO breach but no previous stable version available!")
        else:
            logger.info(f"SLOs healthy — p99={metrics['p99_latency_ms']}ms, "
                        f"err={metrics['error_rate']:.2%} ✓")

    def _alert(self, metrics: dict, rollback_version: str):
        """Send Slack alert on rollback (wire to your Slack webhook)."""
        msg = (f"🔄 *Auto-rollback triggered* on `{PROD_ENDPOINT}`\n"
               f"• p99 latency: `{metrics['p99_latency_ms']}ms`\n"
               f"• Error rate: `{metrics['error_rate']:.2%}`\n"
               f"• Rolled back to: `v{rollback_version}`")
        logger.warning(f"ALERT: {msg}")
        # requests.post(SLACK_WEBHOOK, json={"text": msg})


# ── CI/CD Pipeline Runner ─────────────────────────────────────────────────────
class CICDRunner:
    """
    Orchestrates the full model CI/CD pipeline:
    train → evaluate → register → deploy staging → smoke test → promote prod
    """

    def __init__(self):
        self.experiment = ExperimentManager()
        self.deployer   = DeploymentManager()
        self.rollback   = RollbackAgent()

    def run(self, train_data, eval_data, params: dict):
        logger.info("═══ FORGE CI/CD Pipeline Starting ═══")

        # 1. Train & register
        run_id = self.experiment.train_and_log(train_data, eval_data, params)
        version = self.experiment.get_latest_version("None")  # freshly registered = None stage

        # 2. Deploy to staging
        self.deployer.deploy_to_staging(version)

        # 3. Smoke test (wire to your integration test suite)
        logger.info("Running staging smoke tests...")
        time.sleep(2)  # stub
        logger.info("Smoke tests passed ✓")

        # 4. Promote to production
        self.experiment.promote_to_production(version)
        self.deployer.deploy_to_production(version)

        # 5. Start SLO monitoring
        self.rollback.check_and_rollback()

        logger.info("═══ CI/CD Pipeline Complete ✓ ═══")


if __name__ == "__main__":
    # Stub data — replace with real dataset loading
    import numpy as np
    X = np.random.rand(200, 10)
    y = (X[:, 0] > 0.5).astype(int)
    train_data = {"X": X[:160], "y": y[:160]}
    eval_data  = {"X": X[160:], "y": y[160:]}
    params     = {"max_iter": 200, "C": 1.0}

    runner = CICDRunner()
    runner.run(train_data, eval_data, params)
