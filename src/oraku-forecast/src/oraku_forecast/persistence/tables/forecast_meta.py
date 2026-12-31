from collections.abc import Sequence
from datetime import datetime
from typing import Literal, cast, override

import pandas as pd
from psycopg import sql
from psycopg_pool import AsyncConnectionPool

from aare_timescale.timescale_table import TimescaleTable
from aare_train.fetching.feature_identifiers import FeatureIdentifiers
from aare_train.storage.metadata import AareModel
from oraku_forecast.args import CliArgs


class ForecastMetaTable(TimescaleTable):
    COLUMNS: Sequence[str] = [
        "run_ts",
        "model_name",
        "model_version",
        "status",
        "finished_at",
        "horizon",
        "mlflow_run_name",
        "mlflow_exp_id",
        "mlflow_run_id",
        "features_targets",
        "features_past",
        "features_future",
        "error",
        "service_version",
    ]

    def __init__(self, connection_pool: AsyncConnectionPool):
        super().__init__(connection_pool, "forecast_meta", self.COLUMNS)

    @override
    async def ensure_table_exists(self):
        async with self.connection_pool.connection() as conn:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS forecast_meta
                (
                    run_ts              timestamptz   NOT NULL,
                    model_name          text          NOT NULL,
                    model_version       text          NOT NULL,
                    status              text          NOT NULL,
                    finished_at         timestamptz,
                    horizon             smallint      NOT NULL,
                    mlflow_run_name     text          NOT NULL,
                    mlflow_exp_id       text          NOT NULL,
                    mlflow_run_id       text          NOT NULL,
                    features_targets    text          NOT NULL,
                    features_past       text,
                    features_future     text,
                    error               text,
                    PRIMARY KEY (run_ts)
                );
                """
            )
            # no hypertable

            await conn.execute("ALTER TABLE forecast_meta ADD COLUMN IF NOT EXISTS service_version text;")

    async def insert_metadata(
        self,
        run_ts: datetime,
        model_meta: AareModel,
        features: Sequence[FeatureIdentifiers],
        config_args: CliArgs,
        service_version: str,
        starting_status: str = "started",
    ):
        """
        Store initial information on the run. It should later be updated when the run is finished/crashed.
        Takes the features (including their location, i.e. temp_bern) of every location the model makes a forecast for.
        """

        def _get_features(feature_type: Literal["targets", "past", "future"]):
            names = dict.fromkeys(name for loc_features in features for name in loc_features.get(feature_type) or [])
            return ",".join(names) or None

        # later also add num_samples
        meta = {
            "run_ts": run_ts,
            "model_name": model_meta["name"],
            "model_version": model_meta["version"],
            "status": starting_status,
            "finished_at": None,
            "horizon": config_args.horizon,
            "mlflow_run_name": model_meta["origin"]["mlflow"]["run_name"],
            "mlflow_exp_id": model_meta["origin"]["mlflow"]["exp_id"],
            "mlflow_run_id": model_meta["origin"]["mlflow"]["run_id"],
            "features_targets": _get_features("targets"),
            "features_past": _get_features("past"),
            "features_future": _get_features("future"),
            "error": None,
            "service_version": service_version,
        }

        await self.insert(pd.DataFrame([meta]))

    async def get_last_finished(self, model_meta: AareModel, config_args: CliArgs, service_version: str):
        """
        Get the run_ts of the last run that made a forecast using the same model, horizon and version of the service.
        Runs that failed or crashed don't count, but ones with missing locations do.
        """
        # TODO not sure if we want to use mlflow run id to identify the model here, make sure it's aligned everywhere
        async with self.connection_pool.connection() as conn:
            cursor = await conn.execute(
                sql.SQL(
                    """
                SELECT max(run_ts) FROM {table}
                WHERE status IN ('success', 'partial') AND mlflow_run_id = %(mlflow_run_id)s
                  AND horizon = %(horizon)s AND service_version = %(service_version)s
                """
                ).format(table=sql.Identifier(self.table_name)),
                dict(
                    mlflow_run_id=model_meta["origin"]["mlflow"]["run_id"],
                    horizon=config_args.horizon,
                    service_version=service_version,
                ),
            )
            row = await cursor.fetchone()

        return cast(datetime | None, row[0] if row else None)

    async def update_metadata(self, run_ts: datetime, status: str, error: str | None, finished_at: datetime):
        """
        Update an existing metadata entry with a new status, error and finished_at timestamp, identified by run_ts.
        """
        async with self.connection_pool.connection() as conn:
            await conn.execute(
                sql.SQL(
                    """
                UPDATE {table}
                SET status = %(status)s, error = %(error)s, finished_at = %(finished_at)s
                WHERE run_ts = %(run_ts)s
                """
                ).format(
                    table=sql.Identifier(self.table_name),
                ),
                dict(
                    status=status,
                    error=error,
                    run_ts=run_ts,
                    finished_at=finished_at,
                ),
            )
