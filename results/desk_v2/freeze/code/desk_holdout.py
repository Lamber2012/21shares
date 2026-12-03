"""Freeze fitted research models before downloading a separate holdout sample."""

import argparse
import hashlib
import json
import logging
from pathlib import Path
import re

import numpy as np
import pandas as pd

import desk
import desk_data
import desk_flow
from download import (
    config_identity, create_lock, day_windows, manifest_path, now_utc,
    partition_path, read_json, read_partition, remove_lock, sha256_file, write_json,
)
from quality import audit
from run import load_config


ROOT = Path(__file__).resolve().parent
CODE_FILES = ["desk.py", "desk_data.py", "desk_flow.py", "desk_momentum.py", "desk_charts.py", "desk_holdout.py",
              "analysis.py", "quality.py", "download.py", "run.py"]
DESIGN_FILES = ["docs/RESEARCH_DESIGN_V2.md"]
ARRAY_KEYS = ["profile", "coefficients", "center", "scale", "residuals", "tail_exp_sums",
              "decile_edges", "tercile_edges"]


def json_values(value):
    """Store numerical arrays as ordinary JSON without using pickle files."""
    if isinstance(value, dict):
        return {str(key): json_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_values(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_values(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def restore_arrays(value):
    """Restore only the named numeric arrays used by the forecast helpers."""
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if key in ARRAY_KEYS and isinstance(item, list):
            result[key] = np.asarray(item, dtype=float)
        elif isinstance(item, dict):
            result[key] = restore_arrays(item)
        else:
            result[key] = item
    return result


def relative_path(path):
    """Keep recorded paths inside the project and free of local user names."""
    return Path(path).resolve().relative_to(ROOT).as_posix()


def research_directory(path):
    """Keep freeze files and outputs away from the original data and code."""
    path = Path(path).resolve()
    parts = path.relative_to(ROOT).parts
    if len(parts) < 2 or parts[0] not in ["reports", "results"]:
        raise ValueError("Use a research directory inside reports/ or results/.")
    return path


def fixed_fold(historical, holdout, settings):
    """Fit once before the holdout boundary and keep that model throughout it."""
    left = pd.Timestamp(holdout["start"])
    right = pd.Timestamp(holdout["end"])
    if left != pd.Timestamp(historical["end"]) or left != pd.Timestamp(settings["historical_end_exclusive"]):
        raise ValueError("The holdout must start exactly after the inspected sample.")
    if right <= left:
        raise ValueError("The holdout needs a positive duration.")
    if "holdout_start" in settings and left != pd.Timestamp(settings["holdout_start"]):
        raise ValueError("The holdout start differs from the research design.")
    if "holdout_end_exclusive" in settings and right != pd.Timestamp(settings["holdout_end_exclusive"]):
        raise ValueError("The holdout end differs from the research design.")
    for key in ["symbol", "interval", "base_url"]:
        if historical[key] != holdout[key]:
            raise ValueError("Historical and holdout sources must match.")
    if historical["data_dir"].resolve() == holdout["data_dir"].resolve():
        raise ValueError("Download the holdout to a separate data directory.")
    cal_start = left - pd.Timedelta(days=settings["calibration_days"])
    return {"fold": "frozen_holdout", "fit_start": cal_start - pd.Timedelta(days=settings["fit_days"]),
            "fit_end": cal_start, "cal_start": cal_start, "cal_end": left,
            "test_start": left, "test_end": right}


def unseen_inventory(holdout):
    """Check local date paths without opening any candidate holdout prices."""
    left = pd.Timestamp(holdout["start"]).date()
    right = pd.Timestamp(holdout["end"]).date()
    found = []
    datasets = []
    for folder in sorted((ROOT / "data").iterdir()):
        if not folder.is_dir():
            continue
        processed = sorted(folder.glob("processed/**/date=*"))
        raw_days = sorted(folder.glob("raw/rest/*/1s/*"))
        dates = []
        for path in processed + raw_days:
            match = re.search(r"\d{4}-\d{2}-\d{2}", path.name)
            if match is None:
                continue
            day = pd.Timestamp(match.group()).date()
            dates.append(day.isoformat())
            if left <= day < right and any(path.iterdir()):
                found.append(relative_path(path))
        datasets.append({"dataset": folder.name, "latest_date_path": max(dates) if dates else None,
                         "processed_day_folders": len(processed), "raw_day_folders": len(raw_days)})
    candidate_files = []
    if holdout["data_dir"].exists():
        candidate_files = [path for path in holdout["data_dir"].rglob("*")
                           if path.is_file() and path.name != ".writer.lock"]
    if found or candidate_files:
        raise ValueError("Candidate holdout data already exists locally; do not label a new freeze as untouched.")
    return {"local_date_inventory": datasets, "candidate_market_files_before_freeze": 0,
            "external_observation_history": "Author confirmed this interval had not been used for research."}


def checked_history(config, historical_output):
    """Reuse a completed source audit and verify its receipts and aggregate bytes."""
    historical_output = research_directory(historical_output)
    summary = read_json(historical_output / "summary.json")
    if summary.get("status") != "COMPLETE":
        raise ValueError("Finish the historical research run before freezing its models.")
    quality = summary["quality"]
    if not quality.get("ready_for_analysis") or quality.get("request") != config_identity(config):
        raise ValueError("The historical source audit does not cover the requested data.")
    cache = historical_output / "cache"
    receipt = read_json(cache / "aggregate_receipt.json")
    if receipt["source_cache_key"] != desk.source_cache_key(config, summary["run"]["settings"]):
        raise ValueError("Historical source receipts or aggregation code changed; rerun historical research.")
    for filename, field in [("minutes.parquet", "minute_sha256"), ("second_targets.parquet", "seconds_sha256")]:
        if sha256_file(cache / filename) != receipt[field]:
            raise ValueError("Historical aggregate hash mismatch: " + filename)
    minute = pd.read_parquet(cache / "minutes.parquet")
    seconds = pd.read_parquet(cache / "second_targets.parquet")
    if minute.empty or minute.index.max() >= pd.Timestamp(config["end"]):
        raise ValueError("Historical minute cache extends beyond the inspected sample.")
    if seconds.empty or seconds.index.max() > pd.Timestamp(config["end"]):
        raise ValueError("Historical second targets extend beyond the inspected sample.")
    evidence = {"historical_output": relative_path(historical_output),
                "source_request": quality["request"], "source_quality": quality["quality_status"],
                "source_audit_generated_at": quality["generated_at"],
                "source_cache_key": receipt["source_cache_key"],
                "receipt_sha256": receipt["provenance"]["receipt_sha256"],
                "minute_sha256": receipt["minute_sha256"], "seconds_sha256": receipt["seconds_sha256"]}
    return minute, seconds, evidence


def ready_features(minute, settings):
    """Shift completed minute features once and use the agreed decision grid."""
    features = desk_data.add_desk_features(minute)
    features.index = (features.index + pd.Timedelta(minutes=1)).rename("ready_at")
    return features[(features.index.minute % settings["decision_step_minutes"] == 0) & (features["n"] == 60)]


def freeze_models(args):
    """Save actual fitted models before any holdout acquisition or evaluation."""
    if not args.confirm_unseen:
        raise ValueError("Freezing requires the author's confirmation that the holdout was not used for research.")
    import desk_momentum

    historical = load_config(args.config)
    holdout = load_config(args.holdout_config)
    settings = desk.load_research_config(args.research_config)
    fold = fixed_fold(historical, holdout, settings)
    destination = research_directory(args.freeze_dir)
    if destination.exists():
        raise ValueError("The freeze directory already exists; keep the original frozen bundle.")
    locks = []
    try:
        locks.append(create_lock(historical["data_dir"]))
        locks.append(create_lock(holdout["data_dir"]))
        exposure = unseen_inventory(holdout)
        start_hashes = {name: sha256_file(ROOT / name) for name in CODE_FILES + DESIGN_FILES}
        config_inputs = {"historical_config.json": args.config, "holdout_config.json": args.holdout_config,
                         "research_config.json": args.research_config}
        config_contents = {name: Path(path).read_bytes() for name, path in config_inputs.items()}
        minute, seconds, source = checked_history(historical, args.historical_output)
        features = ready_features(minute, settings)
        models = {}
        for horizon in settings["horizons_minutes"]:
            work = features.join(desk_data.make_targets(minute, horizon), how="inner")
            models[str(horizon)] = desk.fit_forecast_bundle(work, fold, settings, horizon)
        fit = features[(features.index >= fold["fit_start"]) & (features.index < fold["fit_end"])]
        cal = features[(features.index >= fold["cal_start"]) & (features.index < fold["cal_end"])]
        flow = desk_flow.fit_flow_bundle(fit, cal, seconds.reindex(fit.index), fold["fit_end"], settings)
        if flow.get("status") != "ok":
            raise ValueError("The frozen flow models lack enough historical observations.")
        momentum = desk_momentum.fit_momentum_bundle(minute, fold, settings)
        bundle = {"forecasts": models, "flow": {fold["fold"]: flow},
                  "momentum": {fold["fold"]: momentum}}
        # Fail on non-finite parameters before making an immutable freeze directory.
        payload = json.dumps(json_values(bundle), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        unseen_inventory(holdout)
        if any(sha256_file(ROOT / name) != expected for name, expected in start_hashes.items()):
            raise ValueError("Research code or design changed while fitting the frozen models.")
        if any(Path(config_inputs[name]).read_bytes() != content for name, content in config_contents.items()):
            raise ValueError("Research configuration changed while fitting the frozen models.")
        destination.mkdir(parents=True)
        (destination / "models.json").write_bytes(payload)
        code_dir = destination / "code"
        code_dir.mkdir()
        hashes = {}
        for name in CODE_FILES:
            content = (ROOT / name).read_bytes()
            (code_dir / name).write_bytes(content)
            hashes[name] = hashlib.sha256(content).hexdigest()
        design_dir = destination / "design"
        design_dir.mkdir()
        design_hashes = {}
        for name in DESIGN_FILES:
            content = (ROOT / name).read_bytes()
            (design_dir / Path(name).name).write_bytes(content)
            design_hashes[name] = hashlib.sha256(content).hexdigest()
        config_hashes = {}
        for name, content in config_contents.items():
            (destination / name).write_bytes(content)
            config_hashes[name] = hashlib.sha256(content).hexdigest()
        manifest = {"status": "FROZEN", "frozen_at": now_utc(), "design_version": settings["design_version"],
                    "holdout_request": config_identity(holdout), "fold": json_values(fold),
                    "settings": settings, "source": source, "observation_evidence": exposure,
                    "code_sha256": hashes, "design_sha256": design_hashes, "config_sha256": config_hashes,
                    "models_sha256": hashlib.sha256(payload).hexdigest(),
                    "refit_during_holdout": False, "model_serialization": "JSON arrays; no pickle",
                    "inference_policy": "Retain 7/28-day blocks and require at least four blocks; no shorter replacement."}
        write_json(destination / "manifest.json", manifest)
        logging.info("Frozen models saved: %s", destination)
        return manifest
    finally:
        for lock in reversed(locks):
            remove_lock(lock)


def load_frozen(freeze_dir, config_paths=None):
    """Reject altered parameters, configuration or code before reading holdout values."""
    freeze_dir = research_directory(freeze_dir)
    manifest = read_json(freeze_dir / "manifest.json")
    if manifest.get("status") != "FROZEN" or manifest.get("refit_during_holdout") is not False:
        raise ValueError("The saved design is not a fixed-model holdout freeze.")
    if set(manifest["code_sha256"]) != set(CODE_FILES):
        raise ValueError("The frozen code inventory is incomplete.")
    if set(manifest["design_sha256"]) != set(DESIGN_FILES):
        raise ValueError("The frozen research-design inventory is incomplete.")
    if set(manifest["config_sha256"]) != {"historical_config.json", "holdout_config.json", "research_config.json"}:
        raise ValueError("The frozen configuration inventory is incomplete.")
    if sha256_file(freeze_dir / "models.json") != manifest["models_sha256"]:
        raise ValueError("Frozen model hash mismatch.")
    for name, expected in manifest["code_sha256"].items():
        if name not in CODE_FILES:
            raise ValueError("Unexpected code filename in the freeze.")
        if sha256_file(ROOT / name) != expected or sha256_file(freeze_dir / "code" / name) != expected:
            raise ValueError("Code changed after freezing: " + name)
    for name, expected in manifest["design_sha256"].items():
        if sha256_file(ROOT / name) != expected or sha256_file(freeze_dir / "design" / Path(name).name) != expected:
            raise ValueError("The research design changed after freezing: " + name)
    for name, expected in manifest["config_sha256"].items():
        if sha256_file(freeze_dir / name) != expected:
            raise ValueError("Frozen configuration hash mismatch: " + name)
        if config_paths is not None and sha256_file(config_paths[name]) != expected:
            raise ValueError("Current configuration differs from its frozen snapshot: " + name)
    bundle = restore_arrays(read_json(freeze_dir / "models.json"))
    return manifest, bundle


def acquisition_times(config, frozen_at):
    """Require every holdout page to have been acquired after the model freeze."""
    times = []
    cutoff = pd.Timestamp(frozen_at)
    for window in day_windows(config):
        receipt = read_json(manifest_path(config, window))
        if not isinstance(receipt, dict):
            raise ValueError("A holdout acquisition receipt must be a JSON object.")
        pages = receipt.get("raw_pages")
        if not isinstance(pages, list) or not pages:
            raise ValueError("Every holdout day needs non-empty raw-page acquisition evidence.")
        for page in pages:
            if not isinstance(page, dict) or "retrieved_at" not in page:
                raise ValueError("Every holdout page needs an acquisition timestamp.")
            retrieved = pd.Timestamp(page["retrieved_at"])
            if pd.isna(retrieved) or retrieved.tzinfo is None:
                raise ValueError("Holdout acquisition timestamps must be valid UTC instants.")
            if retrieved < cutoff:
                raise ValueError("A holdout page was downloaded before the model freeze.")
            times.append(retrieved)
    if not times:
        raise ValueError("No holdout acquisition receipts were found.")
    return {"raw_pages": len(times), "first_retrieved_at": min(times).isoformat(),
            "last_retrieved_at": max(times).isoformat()}


def historical_tail(config, cutoff):
    """Carry the last known seconds across the boundary without changing raw data."""
    window = day_windows(config)[-1]
    receipt = read_json(manifest_path(config, window))
    path = partition_path(config, window)
    if sha256_file(path) != receipt["parquet_sha256"]:
        raise ValueError("Historical boundary partition hash mismatch.")
    frame = read_partition(path)
    cutoff = pd.Timestamp(cutoff)
    tail = frame[(frame["open_time"] >= cutoff - pd.Timedelta(minutes=6)) & (frame["open_time"] < cutoff)].copy()
    if tail.empty or tail["open_time"].iloc[-1] != cutoff - pd.Timedelta(seconds=1):
        raise ValueError("The historical boundary context is missing.")
    return tail


def write_holdout_note(tables, summary, output):
    """Report the untouched interval separately and retain its short-sample limits."""
    scores = tables["forecast_scores"]
    capacity = scores[(scores["stage"] == "All") & (scores["horizon_minutes"] == 15) &
                      (scores["target"] == "turnover_usdt")]
    rows = [[row.model, f"{row.samples:,}", f"{row.log_mae:.5f}", f"{row.mae / 1e6:.3f}"]
            for row in capacity.itertuples(index=False)]
    lines = ["# Frozen Holdout Evaluation", "",
             "The author confirmed that this interval had not been used for research before the design was frozen. "
             "The local inventory contained no candidate-period market files at that point. "
             "This declaration and the acquisition timestamps are recorded in the freeze and result summaries.", "",
             "- Interval: " + summary["evaluation_start"] + " to " + summary["evaluation_end_exclusive"] + " (end exclusive).",
             "- Model freeze: " + summary["frozen_at"] + ".",
             "- Fitted coefficients, calibration residuals, state thresholds and flow controls stayed fixed for the entire interval.",
             "- Completed observations update rolling and EWMA inputs. Holdout outcomes never refit the models or thresholds.", "",
             "## Capacity at the primary 15-minute horizon", "",
             desk.markdown_table(["Model", "Decisions", "Log-MAE", "MAE (USDT m)"], rows), "",
             "The raw-baseline table separately reports persistence and EWMA without forecast-distribution calibration. "
             "Risk tables retain raw QLIKE losses, quantile coverage and probability reliability. "
             "Flow tables retain the matched benchmark, reversal controls and formal state-interaction estimates.", "",
             "Daily momentum tables separately compare the frozen 1-, 7- and 28-day signals with buy-and-hold, "
             "simple reversal and past-calibrated long/cash exposure controls. Their costs and execution timing "
             "follow the same settings recorded before acquisition.", "",
             "## Interpretation", "",
             f"The interval contains {summary['calendar_days']} calendar days. The frozen inference rule requires at least four "
             "calendar blocks. This sample cannot support the planned 7-day or 28-day block inference. "
             "Point estimates remain descriptive, while unsupported intervals and p-values remain undefined. "
             "The study does not replace the planned block lengths with shorter ones after seeing the data.", "",
             "## Detailed validation", "",
             "[Stronger benchmarks, controls and decision cases](VALIDATION_NOTE.md)", "",
             "Order completion remains a turnover-based capacity proxy. Delayed second-open prices are execution proxies. "
             "Neither output establishes actual fills or implementation costs. These observations are now inspected and cannot be "
             "reused as a new untouched test after further method changes.", ""]
    for path in sorted((output / "figures").glob("*.png")):
        lines.append("- [" + path.stem.replace("_", " ") + "](figures/" + path.name + ")")
    (output / "RESEARCH_NOTE.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate_holdout(args):
    """Audit new data and evaluate the serialized models without fitting again."""
    paths = {"historical_config.json": args.config, "holdout_config.json": args.holdout_config,
             "research_config.json": args.research_config}
    manifest, bundle = load_frozen(args.freeze_dir, paths)
    import desk_momentum
    from desk_charts import draw_validation_charts

    historical = load_config(args.config)
    holdout = load_config(args.holdout_config)
    settings = manifest["settings"]
    fold = fixed_fold(historical, holdout, settings)
    if json_values(fold) != manifest["fold"] or config_identity(holdout) != manifest["holdout_request"]:
        raise ValueError("The evaluation interval differs from the frozen design.")
    output = research_directory(args.output_dir)
    frozen_dir = research_directory(args.freeze_dir)
    if output == frozen_dir or output in frozen_dir.parents or frozen_dir in output.parents:
        raise ValueError("Keep evaluation outputs separate from the frozen files.")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", {"status": "RUNNING", "started_at": now_utc(),
                                         "frozen_at": manifest["frozen_at"]})
    locks = []
    try:
        locks.append(create_lock(historical["data_dir"]))
        locks.append(create_lock(holdout["data_dir"]))
        minute, seconds, source = checked_history(historical, ROOT / manifest["source"]["historical_output"])
        if source != manifest["source"]:
            raise ValueError("Historical source evidence changed after freezing.")
        timing = acquisition_times(holdout, manifest["frozen_at"])
        quality, _, _ = audit(holdout)
        if not quality["ready_for_analysis"]:
            write_json(output / "summary.json", {"status": "SOURCE_QUALITY_FAIL", "quality": quality})
            return 2
        tail = historical_tail(historical, holdout["start"])
        new_minute, new_seconds, provenance = desk_data.load_desk_data(holdout, settings, initial_tail=tail)
        minute = pd.concat([minute, new_minute]).sort_index()
        seconds = pd.concat([seconds.loc[seconds.index < fold["test_start"]], new_seconds]).sort_index()
        if not minute.index.is_unique or not seconds.index.is_unique:
            raise ValueError("Historical context and holdout observations overlap.")
        features = ready_features(minute, settings)
        tables, states = desk.run_forecasts(minute, features, [fold], settings, output / "cache",
                                           frozen_models=bundle["forecasts"])
        tables.update(desk.outcome_tables(minute, states, settings))
        tables["forecast_inference"] = desk.forecast_inference(tables["forecast_daily"], settings)
        primary = states[states["horizon_minutes"] == settings["primary_horizon_minutes"]]
        tables.update(desk_flow.flow_research(features, seconds, primary, [fold], settings,
                                             frozen_models=bundle["flow"]))
        tables.update(desk_momentum.momentum_research(minute, [fold], settings,
                                                     frozen_models=bundle["momentum"]))
        tables["decision_cases"] = desk.decision_case_table(states, settings, holdout=True)
        tables["walk_forward_folds"] = pd.DataFrame([fold])
        table_dir = output / "tables"
        table_dir.mkdir(exist_ok=True)
        for name, table in tables.items():
            table.to_csv(table_dir / (name + ".csv"), index=False, encoding="utf-8")
        period = ("Frozen temporal holdout | " + fold["test_start"].strftime("%Y-%m-%d") + " to " +
                  fold["test_end"].strftime("%Y-%m-%d") + " UTC (end exclusive)")
        draw_validation_charts(tables, output / "figures", period, settings)
        days = int((fold["test_end"] - fold["test_start"]) / pd.Timedelta(days=1))
        summary = {"status": "COMPLETE", "generated_at": now_utc(), "quality": quality,
                   "frozen_at": manifest["frozen_at"], "freeze_manifest_sha256": sha256_file(frozen_dir / "manifest.json"),
                   "models_sha256": manifest["models_sha256"], "code_sha256": manifest["code_sha256"],
                   "design_sha256": manifest["design_sha256"], "config_sha256": manifest["config_sha256"],
                   "settings": settings, "source": source, "provenance": provenance, "acquisition": timing,
                   "evaluation_start": fold["test_start"].isoformat(),
                   "evaluation_end_exclusive": fold["test_end"].isoformat(), "calendar_days": days,
                   "decision_samples_primary_horizon": len(primary), "refit_during_holdout": False,
                   "fresh_holdout_evaluated": True, "raw_data_changed": False,
                   "observation_evidence": manifest["observation_evidence"],
                   "table_count": len(tables), "figure_count": len(list((output / "figures").glob("*.png"))),
                   "validation_scope": "Previously uninspected temporal holdout; frozen models; descriptive short-sample evaluation",
                   "inference_scope": "Descriptive only where fewer than four frozen block lengths are available."}
        desk.write_validation_note(tables, summary, output, settings)
        write_holdout_note(tables, summary, output)
        write_json(output / "summary.json", summary)
        logging.info("Frozen holdout evaluation complete: %s", output)
        return 0
    except Exception as error:
        write_json(output / "summary.json", {"status": "FAILED", "error_type": type(error).__name__,
                                             "updated_at": now_utc(), "frozen_at": manifest["frozen_at"]})
        raise
    finally:
        for lock in reversed(locks):
            remove_lock(lock)


def main(argv=None):
    """Keep model freezing, market-data acquisition and evaluation as separate steps."""
    parser = argparse.ArgumentParser(description="Freeze historical models, then evaluate an untouched interval")
    parser.add_argument("command", choices=["freeze", "evaluate"])
    parser.add_argument("--config", type=Path, default=Path("configs/full.json"))
    parser.add_argument("--holdout-config", type=Path, default=Path("configs/holdout.json"))
    parser.add_argument("--research-config", type=Path, default=Path("configs/desk.json"))
    parser.add_argument("--historical-output", type=Path, default=Path("reports/full/desk_v2"))
    parser.add_argument("--freeze-dir", type=Path, default=Path("results/desk_v2/freeze"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/holdout/desk"))
    parser.add_argument("--confirm-unseen", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.command == "freeze":
            freeze_models(args)
            return 0
        return evaluate_holdout(args)
    except KeyboardInterrupt:
        logging.error("Interrupted; preserve the existing frozen models and acquisition receipts.")
        return 130
    except Exception:
        logging.exception("Frozen holdout step failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
