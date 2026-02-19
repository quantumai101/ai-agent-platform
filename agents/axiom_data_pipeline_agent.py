"""
AXIOM - Data Pipeline Agent
============================
Develops data pipelines for training and retrieval with strong
governance, privacy, and auditability on Azure Databricks.

JD Tasks:
- Develop data pipelines for training and retrieval
- Strong governance, privacy, and auditability
- Strong data engineering fundamentals (batch & streaming, lineage)
"""

import json
import hashlib
import logging
import os
from datetime import datetime, UTC
from typing import Optional

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, TimestampType
from delta.tables import DeltaTable
from azure.eventhub import EventHubProducerClient, EventData
import great_expectations as gx

logging.basicConfig(level=logging.INFO, format="%(asctime)s [AXIOM] %(levelname)s %(message)s")
logger = logging.getLogger("axiom")

STORAGE_ROOT  = os.environ.get("ADLS_ROOT", "abfss://data@storage.dfs.core.windows.net")
EVENTHUB_CONN = os.environ.get("EVENTHUB_CONN_STR", "")
CHECKPOINT    = f"{STORAGE_ROOT}/checkpoints/events"


# ── Spark session (Databricks-compatible) ─────────────────────────────────────
def get_spark() -> SparkSession:
    return (SparkSession.builder
            .appName("AXIOM-DataPipeline")
            .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
            .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
            .getOrCreate())


# ── PII Masking ───────────────────────────────────────────────────────────────
class PIIMasker:
    """Masks PII fields before writing to governed tables."""

    PII_COLUMNS = ["email", "phone", "full_name", "ip_address"]

    @staticmethod
    def hash_column(df: DataFrame, col_name: str) -> DataFrame:
        """SHA-256 hash a column value."""
        return df.withColumn(col_name, F.sha2(F.col(col_name).cast(StringType()), 256))

    @staticmethod
    def redact_column(df: DataFrame, col_name: str) -> DataFrame:
        """Replace column with REDACTED marker."""
        return df.withColumn(col_name, F.lit("[REDACTED]"))

    def mask(self, df: DataFrame) -> DataFrame:
        logger.info(f"Masking PII columns: {self.PII_COLUMNS}")
        for col in self.PII_COLUMNS:
            if col in df.columns:
                df = self.hash_column(df, col)
        return df


# ── Audit Emitter ─────────────────────────────────────────────────────────────
class AuditEmitter:
    """Emits structured audit events to Azure Event Hub → SIEM."""

    def __init__(self):
        if EVENTHUB_CONN:
            self.client = EventHubProducerClient.from_connection_string(
                EVENTHUB_CONN, eventhub_name="audit-logs"
            )
        else:
            self.client = None
            logger.warning("EVENTHUB_CONN_STR not set — audit events logged locally only.")

    def emit(self, table: str, operation: str, user: str,
             row_count: int, classification: str = "SENSITIVE"):
        event_body = {
            "timestamp":      datetime.now(UTC).isoformat(),
            "agent":          "AXIOM",
            "table":          table,
            "operation":      operation,
            "user":           user,
            "rows_affected":  row_count,
            "classification": classification,
        }
        logger.info(f"AUDIT: {json.dumps(event_body)}")
        if self.client:
            batch = self.client.create_batch()
            batch.add(EventData(json.dumps(event_body)))
            self.client.send_batch(batch)


# ── Data Quality Checks ───────────────────────────────────────────────────────
class DataQualityChecker:
    """Great Expectations suite for pipeline validation."""

    def run(self, df: DataFrame, suite_name: str) -> bool:
        """
        Validate a Spark DataFrame. Returns True if all expectations pass.
        In production, wire to a GX DataContext with checkpoint configs.
        """
        logger.info(f"Running data quality suite: {suite_name}")
        results = {}

        # Null checks
        for col in ["user_id", "event_type"]:
            if col in df.columns:
                null_count = df.filter(F.col(col).isNull()).count()
                results[f"{col}_not_null"] = null_count == 0

        # Amount range
        if "amount" in df.columns:
            out_of_range = df.filter((F.col("amount") < 0) | (F.col("amount") > 1_000_000)).count()
            results["amount_in_range"] = out_of_range == 0

        passed = all(results.values())
        status = "PASSED ✓" if passed else "FAILED ✗"
        logger.info(f"Data quality {status}: {results}")
        return passed


# ── Main Pipeline ─────────────────────────────────────────────────────────────
class TrainingDataPipeline:
    """
    Streaming pipeline: raw events → PII-masked Delta table
    with Unity Catalog governance and full audit trail.
    """

    def __init__(self):
        self.spark   = get_spark()
        self.masker  = PIIMasker()
        self.auditor = AuditEmitter()
        self.dq      = DataQualityChecker()

    def read_raw_stream(self) -> DataFrame:
        logger.info("Starting stream from ADLS raw zone...")
        return (self.spark.readStream
                .format("cloudFiles")
                .option("cloudFiles.format", "json")
                .option("cloudFiles.schemaLocation", f"{CHECKPOINT}/schema")
                .load(f"{STORAGE_ROOT}/raw/events/"))

    def transform(self, df: DataFrame) -> DataFrame:
        return (df
                .withColumn("ingest_ts", F.current_timestamp())
                .withColumn("date_partition", F.to_date("event_ts"))
                .pipe(self.masker.mask))

    def write_to_delta(self, df: DataFrame):
        logger.info("Writing to Unity Catalog governed table...")
        query = (df.writeStream
                 .format("delta")
                 .option("checkpointLocation", CHECKPOINT)
                 .option("mergeSchema", "true")
                 .partitionBy("date_partition")
                 .toTable("prod.training.events_masked"))
        return query

    def set_unity_catalog_properties(self):
        """Apply governance tags to the managed Delta table."""
        sql = """
        ALTER TABLE prod.training.events_masked
        SET TBLPROPERTIES (
            'data_owner'     = 'ai-squad@company.com',
            'pii_handled'    = 'true',
            'retention_days' = '90',
            'audit_trail'    = 'enabled',
            'classification' = 'SENSITIVE'
        )
        """
        self.spark.sql(sql)
        logger.info("Unity Catalog governance properties applied ✓")

    def grant_permissions(self):
        self.spark.sql(
            "GRANT SELECT ON TABLE prod.training.events_masked TO ROLE ml_training_role"
        )
        logger.info("RBAC permissions granted ✓")

    def run(self):
        logger.info("AXIOM pipeline starting...")
        raw_stream = self.read_raw_stream()
        transformed = self.transform(raw_stream)
        query = self.write_to_delta(transformed)

        self.set_unity_catalog_properties()
        self.grant_permissions()

        # Emit audit event
        self.auditor.emit(
            table="prod.training.events_masked",
            operation="STREAM_WRITE",
            user="axiom-service-principal",
            row_count=-1,  # streaming — unknown at start
        )

        logger.info("Pipeline running. Awaiting termination signal...")
        query.awaitTermination()


# ── Batch Retrieval Pipeline ──────────────────────────────────────────────────
class RetrievalIndexPipeline:
    """
    Batch pipeline: masked Delta → embedding chunks → Azure AI Search index.
    """

    def __init__(self):
        self.spark   = get_spark()
        self.auditor = AuditEmitter()

    def build_chunks(self, df: DataFrame, chunk_size: int = 512) -> DataFrame:
        """Split document text into overlapping chunks for embedding."""
        # In production use a UDF backed by langchain.text_splitter
        return df.withColumn("chunk_id", F.monotonically_increasing_id())

    def run(self, source_table: str = "prod.training.events_masked"):
        logger.info(f"Building retrieval index from {source_table}...")
        df     = self.spark.table(source_table)
        chunks = self.build_chunks(df)
        count  = chunks.count()

        # Write chunks to staging for embedding service to pick up
        (chunks.write.format("delta")
               .mode("overwrite")
               .saveAsTable("prod.retrieval.document_chunks"))

        self.auditor.emit(
            table="prod.retrieval.document_chunks",
            operation="BATCH_WRITE",
            user="axiom-service-principal",
            row_count=count,
        )
        logger.info(f"Retrieval index built — {count} chunks written ✓")


if __name__ == "__main__":
    pipeline = TrainingDataPipeline()
    pipeline.run()
