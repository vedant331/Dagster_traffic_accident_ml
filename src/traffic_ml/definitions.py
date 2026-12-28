"""Entry point that tells Dagster which assets exist."""
import dagster as dg

from traffic_ml import assets

defs = dg.Definitions(
    assets=dg.load_assets_from_package_module(assets),
    executor=dg.in_process_executor,
)
