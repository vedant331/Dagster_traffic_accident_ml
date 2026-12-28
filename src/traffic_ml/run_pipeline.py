"""Run selected assets and report what executed and how long it took."""
import argparse
import time
import warnings

import dagster as dg
import yaml

from traffic_ml import assets

warnings.filterwarnings("ignore", category=dg.BetaWarning)

QUIET = {"loggers": {"console": {"config": {"log_level": "ERROR"}}}}


def run_pipeline(selection="*", settings=None):
    all_assets = dg.load_assets_from_package_module(assets)
    start = time.perf_counter()
    result = dg.materialize(
        all_assets,
        selection=selection,
        instance=dg.DagsterInstance.get(),
        run_config={**QUIET, **(settings or {})},
        raise_on_error=False,
    )
    total_seconds = time.perf_counter() - start

    asset_seconds = {
        event.step_key: event.step_success_data.duration_ms / 1000
        for event in result.all_events if event.is_step_success
    }
    all_names = {key.to_user_string() for asset in all_assets for key in asset.keys}
    return {
        "success": result.success,
        "run_id": result.run_id,
        "total_seconds": total_seconds,
        "asset_seconds": asset_seconds,
        "not_run": sorted(all_names - set(asset_seconds)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select", default="*", help="Dagster asset selection")
    parser.add_argument("--config", help="Optional YAML file with asset settings")
    args = parser.parse_args()

    settings = None
    if args.config:
        with open(args.config, encoding="utf-8") as file:
            settings = yaml.safe_load(file)

    summary = run_pipeline(args.select, settings)
    print("Executed:")
    for name, seconds in summary["asset_seconds"].items():
        print(f"  {name:<32}{seconds:8.2f} s")
    print("Did not run:", ", ".join(summary["not_run"]) or "none")
    print("Success    :", summary["success"])
    print("Run ID     :", summary["run_id"])
    print(f"Total time : {summary['total_seconds']:.2f} s")
    raise SystemExit(0 if summary["success"] else 1)


if __name__ == "__main__":
    main()
