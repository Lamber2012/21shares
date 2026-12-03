"""Check freeze integrity and replay without reading unseen market data."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import desk
import desk_data
import desk_holdout


def source_configs(tmp_path):
    """Keep two distinct source locations with adjacent coverage windows."""
    common = {"symbol": "BTCUSDT", "interval": "1s", "base_url": "https://example.invalid"}
    historical = dict(common, start=pd.Timestamp("2023-01-01", tz="UTC"),
                      end=pd.Timestamp("2026-11-06", tz="UTC"), data_dir=tmp_path / "data/full")
    holdout = dict(common, start=pd.Timestamp("2026-11-06", tz="UTC"),
                   end=pd.Timestamp("2026-12-03", tz="UTC"), data_dir=tmp_path / "data/holdout")
    settings = {"historical_end_exclusive": "2026-11-06T00:00:00Z", "fit_days": 180, "calibration_days": 28}
    return historical, holdout, settings


def test_single_holdout_fold_finishes_calibration_before_first_new_observation(tmp_path):
    """Use the same fitted parameters across the entire 27-day interval."""
    historical, holdout, settings = source_configs(tmp_path)
    fold = desk_holdout.fixed_fold(historical, holdout, settings)
    assert fold["fit_start"] == pd.Timestamp("2026-04-12", tz="UTC")
    assert fold["fit_end"] == fold["cal_start"] == pd.Timestamp("2026-10-09", tz="UTC")
    assert fold["cal_end"] == fold["test_start"] == pd.Timestamp("2026-11-06", tz="UTC")
    assert fold["test_end"] == pd.Timestamp("2026-12-03", tz="UTC")
    assert (fold["test_end"] - fold["test_start"]).days == 27


@pytest.mark.parametrize("change", ["same_folder", "gap", "different_symbol", "changed_frozen_end"])
def test_holdout_rejects_source_or_boundary_changes(tmp_path, change):
    """A held-out run cannot silently change its source or interval."""
    historical, holdout, settings = source_configs(tmp_path)
    if change == "same_folder":
        holdout["data_dir"] = historical["data_dir"]
    elif change == "gap":
        holdout["start"] += pd.Timedelta(days=1)
    elif change == "different_symbol":
        holdout["symbol"] = "ETHUSDT"
    else:
        settings["holdout_end_exclusive"] = "2026-12-02T00:00:00Z"
    with pytest.raises(ValueError):
        desk_holdout.fixed_fold(historical, holdout, settings)


def test_unseen_inventory_reads_paths_without_reading_market_payloads(tmp_path, monkeypatch):
    """An intentionally invalid old Parquet file is enough for a metadata audit."""
    monkeypatch.setattr(desk_holdout, "ROOT", tmp_path)
    historical, holdout, _ = source_configs(tmp_path)
    folder = historical["data_dir"] / "processed/BTCUSDT/1s/date=2026-11-05"
    folder.mkdir(parents=True)
    (folder / "old.parquet").write_bytes(b"not a parquet payload")
    evidence = desk_holdout.unseen_inventory(holdout)
    assert evidence["candidate_market_files_before_freeze"] == 0
    assert evidence["local_date_inventory"][0]["latest_date_path"] == "2026-11-05"


@pytest.mark.parametrize("location", ["processed", "raw", "candidate_other_file"])
def test_unseen_inventory_refuses_preexisting_candidate_data(tmp_path, monkeypatch, location):
    """Candidate files count as exposure even if no calculation has used them."""
    monkeypatch.setattr(desk_holdout, "ROOT", tmp_path)
    historical, holdout, _ = source_configs(tmp_path)
    if location == "processed":
        path = historical["data_dir"] / "processed/BTCUSDT/1s/date=2026-11-06/already.parquet"
    elif location == "raw":
        path = historical["data_dir"] / "raw/rest/BTCUSDT/1s/2026-11-06/already.json.gz"
    else:
        path = holdout["data_dir"] / "unexpected.bin"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"unread")
    with pytest.raises(ValueError, match="already exists"):
        desk_holdout.unseen_inventory(holdout)


def frozen_fixture(tmp_path, monkeypatch):
    """Write a small hash-checked bundle and the code/configuration snapshots."""
    monkeypatch.setattr(desk_holdout, "ROOT", tmp_path)
    folder = tmp_path / "results/desk_v2/freeze"
    (folder / "code").mkdir(parents=True)
    hashes = {}
    for name in desk_holdout.CODE_FILES:
        content = ("# " + name + "\n").encode("ascii")
        (tmp_path / name).write_bytes(content)
        (folder / "code" / name).write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    (folder / "design").mkdir()
    designs = {}
    for name in desk_holdout.DESIGN_FILES:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        content = b"Frozen research choices.\n"
        path.write_bytes(content)
        (folder / "design" / Path(name).name).write_bytes(content)
        designs[name] = hashlib.sha256(content).hexdigest()
    payload = json.dumps({"forecasts": {"5": {"models": {"turnover_usdt|seasonal": {
        "fitted": {"profile": [1.0, 2.0]}, "distribution": {"residuals": [0.0, 0.1]}}}}}, "flow": {}}).encode()
    (folder / "models.json").write_bytes(payload)
    configs = {}
    paths = {}
    for name in ["historical_config.json", "holdout_config.json", "research_config.json"]:
        (folder / name).write_text("{}", encoding="ascii")
        (tmp_path / name).write_text("{}", encoding="ascii")
        configs[name] = hashlib.sha256(b"{}").hexdigest()
        paths[name] = tmp_path / name
    manifest = {"status": "FROZEN", "refit_during_holdout": False,
                "code_sha256": hashes, "design_sha256": designs, "config_sha256": configs,
                "models_sha256": hashlib.sha256(payload).hexdigest()}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="ascii")
    return folder, paths


def test_frozen_bundle_restores_prediction_arrays(tmp_path, monkeypatch):
    """The loader preserves numerical arrays without executing pickle payloads."""
    folder, paths = frozen_fixture(tmp_path, monkeypatch)
    _, bundle = desk_holdout.load_frozen(folder, paths)
    node = bundle["forecasts"]["5"]["models"]["turnover_usdt|seasonal"]
    np.testing.assert_array_equal(node["fitted"]["profile"], [1.0, 2.0])
    assert isinstance(node["distribution"]["residuals"], np.ndarray)


@pytest.mark.parametrize("changed", ["models", "current_code", "snapshot_code", "configuration", "design", "inventory"])
def test_frozen_bundle_rejects_tampering(tmp_path, monkeypatch, changed):
    """Each input is checked before a replay can read the new market sample."""
    folder, paths = frozen_fixture(tmp_path, monkeypatch)
    if changed == "models":
        path = folder / "models.json"
    elif changed == "current_code":
        path = tmp_path / "desk.py"
    elif changed == "snapshot_code":
        path = folder / "code/desk.py"
    elif changed == "configuration":
        path = paths["holdout_config.json"]
    elif changed == "design":
        path = tmp_path / desk_holdout.DESIGN_FILES[0]
    else:
        path = folder / "manifest.json"
        manifest = json.loads(path.read_text())
        del manifest["code_sha256"]["desk.py"]
        path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="inventory"):
            desk_holdout.load_frozen(folder, paths)
        return
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        desk_holdout.load_frozen(folder, paths)


def test_freezing_requires_observation_confirmation():
    """External observation history cannot be inferred from local file absence."""
    with pytest.raises(ValueError, match="confirmation"):
        desk_holdout.freeze_models(SimpleNamespace(confirm_unseen=False))


@pytest.mark.parametrize("time,valid", [("2026-12-03T09:00:01Z", True), ("2026-12-03T08:59:59Z", False),
                                       ("NaT", False), ("2026-12-03T09:00:01", False)])
def test_acquisition_must_follow_the_freeze(tmp_path, monkeypatch, time, valid):
    """Old cached downloads cannot be relabelled as newly acquired holdout data."""
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps({"raw_pages": [{"retrieved_at": time}]}))
    monkeypatch.setattr(desk_holdout, "day_windows", lambda config: [{}])
    monkeypatch.setattr(desk_holdout, "manifest_path", lambda config, window: path)
    if valid:
        result = desk_holdout.acquisition_times({}, "2026-12-03T09:00:00Z")
        assert result["raw_pages"] == 1
    else:
        with pytest.raises(ValueError):
            desk_holdout.acquisition_times({}, "2026-12-03T09:00:00Z")


def test_resumed_download_keeps_the_first_post_freeze_acquisition_time(tmp_path, monkeypatch):
    """An interrupted fetch may reuse pages while preserving their original timestamps."""
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps({"materialized_at": "2026-12-03T12:00:00Z", "raw_pages": [
        {"retrieved_at": "2026-12-03T09:01:00Z"}, {"retrieved_at": "2026-12-03T11:59:00Z"}]}))
    monkeypatch.setattr(desk_holdout, "day_windows", lambda config: [{}])
    monkeypatch.setattr(desk_holdout, "manifest_path", lambda config, window: path)
    result = desk_holdout.acquisition_times({}, "2026-12-03T09:00:00Z")
    assert result["raw_pages"] == 2
    assert result["first_retrieved_at"] == "2026-12-03T09:01:00+00:00"
    assert result["last_retrieved_at"] == "2026-12-03T11:59:00+00:00"


def test_every_requested_day_needs_acquisition_evidence(tmp_path, monkeypatch):
    """One proven day cannot stand in for a different day's missing receipts."""
    paths = [tmp_path / "day1.json", tmp_path / "day2.json"]
    paths[0].write_text(json.dumps({"raw_pages": [{"retrieved_at": "2026-12-03T09:01:00Z"}]}))
    paths[1].write_text(json.dumps({"raw_pages": []}))
    monkeypatch.setattr(desk_holdout, "day_windows", lambda config: [0, 1])
    monkeypatch.setattr(desk_holdout, "manifest_path", lambda config, window: paths[window])
    with pytest.raises(ValueError, match="Every holdout day"):
        desk_holdout.acquisition_times({}, "2026-12-03T09:00:00Z")


def synthetic_minutes():
    """Use a small changing series to check full forecast replay."""
    index = pd.date_range("2024-01-01", "2024-01-05", freq="min", tz="UTC", inclusive="left")
    x = np.arange(len(index), dtype=float)
    minute = pd.DataFrame(index=index)
    minute["close"] = 100 * np.exp(0.002 * np.sin(x / 41) + x * 1e-6)
    minute["open"] = minute["close"]
    minute["high"] = minute["close"] * 1.0002
    minute["low"] = minute["close"] * 0.9999
    minute["quote_volume"] = 1e6 * (1.2 + np.sin(x / 53))
    minute["volume"] = minute["quote_volume"] / minute["close"]
    minute["trade_count"] = 100 + (x % 100)
    minute["taker_buy_quote_volume"] = minute["quote_volume"] * (0.5 + 0.1 * np.sin(x / 17))
    minute["n"] = 60
    minute["valid_returns"] = 60
    minute["rv2"] = 1e-8 * (1.2 + np.sin(x / 67))
    return desk_data.minute_features(minute)


def test_serialized_forecast_replay_never_calls_fitting_or_calibration(tmp_path, monkeypatch):
    """Reload actual model parameters and obtain identical forecasts with fitting disabled."""
    minute = synthetic_minutes()
    settings = json.loads((Path(desk.__file__).parent / "configs/desk.json").read_text())
    settings.update({"horizons_minutes": [5], "primary_horizon_minutes": 5,
                     "min_fit_rows": 20, "min_calibration_rows": 20,
                     "order_notionals_usdt": [1000000], "participation_rates": [.05], "bootstrap_draws": 199})
    fold = {"fold": "frozen_holdout", "fit_start": pd.Timestamp("2024-01-01", tz="UTC"),
            "fit_end": pd.Timestamp("2024-01-03", tz="UTC"), "cal_start": pd.Timestamp("2024-01-03", tz="UTC"),
            "cal_end": pd.Timestamp("2024-01-04", tz="UTC"), "test_start": pd.Timestamp("2024-01-04", tz="UTC"),
            "test_end": pd.Timestamp("2024-01-05", tz="UTC")}
    features = desk_holdout.ready_features(minute, settings)
    work = features.join(desk_data.make_targets(minute, 5))
    frozen = desk.fit_forecast_bundle(work, fold, settings, 5)
    restored = desk_holdout.restore_arrays(json.loads(json.dumps(desk_holdout.json_values(frozen), allow_nan=False)))
    before_tables, before_states = desk.run_forecasts(minute, features, [fold], settings, tmp_path / "before")

    def refuse(*args, **kwargs):
        """Make any hidden refitting fail the test immediately."""
        raise AssertionError("Frozen replay called a fitting helper")

    for name in ["fit_forecast_bundle", "fit_log_model", "calibrate_distribution", "state_thresholds"]:
        monkeypatch.setattr(desk, name, refuse)
    after_tables, after_states = desk.run_forecasts(minute, features, [fold], settings, tmp_path / "after",
                                                   frozen_models={"5": restored})
    pd.testing.assert_frame_equal(before_states, after_states)
    pd.testing.assert_frame_equal(before_tables["forecast_scores"], after_tables["forecast_scores"])
    assert after_tables["forecast_fit_audit"]["frozen_replay"].all()
