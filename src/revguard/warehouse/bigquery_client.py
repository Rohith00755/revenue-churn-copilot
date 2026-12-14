"""Google Cloud BigQuery analytical warehouse adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .base import WarehouseClient


class BigQueryWarehouse(WarehouseClient):
    """Production GCP BigQuery warehouse adapter."""

    backend_name = "bigquery"

    def __init__(self, project_id: str, dataset: str, location: str = "us-central1") -> None:
        try:
            from google.cloud import bigquery  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "google-cloud-bigquery is required for BigQuery backend. "
                "Install with: pip install -e '.[gcp]'"
            ) from exc

        if not project_id:
            raise ValueError("GOOGLE_CLOUD_PROJECT must be set when using the BigQuery backend.")
        self.project_id = project_id
        self.dataset = dataset
        self.location = location
        self._bigquery = bigquery
        self.client = bigquery.Client(project=project_id, location=location)

    def execute_query(self, sql: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
        job_config = self._bigquery.QueryJobConfig()
        rendered_sql = sql
        if params:
            for k in params:
                rendered_sql = rendered_sql.replace(f"${k}", f"@{k}")
            job_config.query_parameters = [
                self._bigquery.ScalarQueryParameter(k, "STRING", str(v))
                for k, v in params.items()
            ]
        return self.client.query(rendered_sql, job_config=job_config).to_dataframe()

    def deploy_schema_and_mart(self, schema_sql_path: Path) -> None:
        raw_sql = schema_sql_path.read_text(encoding="utf-8")
        sql = raw_sql.replace("`revguard_analytics`", f"`{self.project_id}.{self.dataset}`").replace(
            "`revguard_analytics.", f"`{self.project_id}.{self.dataset}."
        )
        self.client.query(sql).result()

    def list_tables(self) -> list[str]:
        tables = self.client.list_tables(f"{self.project_id}.{self.dataset}")
        return sorted(t.table_id for t in tables)

    def get_schema_summary(self) -> str:
        sql = f"""
        SELECT table_name, column_name, data_type
        FROM `{self.project_id}.{self.dataset}.INFORMATION_SCHEMA.COLUMNS`
        ORDER BY table_name, ordinal_position
        """
        df = self.execute_query(sql)
        lines: list[str] = []
        for table_name, group in df.groupby("table_name", sort=False):
            cols = ", ".join(f"{r.column_name} ({r.data_type})" for r in group.itertuples())
            lines.append(f"- {self.dataset}.{table_name}: {cols}")
        return "\n".join(lines)
