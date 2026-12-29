import pandas as pd
from smartrepair.features import build_daily_table

def test_daily_feature_table_has_target_and_no_future_columns():
    dates = pd.date_range("2015-01-01", periods=10, freq="D")
    telemetry = pd.DataFrame([{"machineID": 1, "datetime": d + pd.Timedelta(hours=h),
        "volt": 170, "rotate": 450, "pressure": 100, "vibration": 40}
        for d in dates for h in range(2)])
    machines = pd.DataFrame([{"machineID": 1, "model": "model1", "age": 2}])
    errors = pd.DataFrame(columns=["machineID", "datetime", "errorID"])
    maint = pd.DataFrame({"machineID": pd.Series(dtype="int64"), "datetime": pd.Series(dtype="datetime64[ns]"), "comp": pd.Series(dtype="object")})
    failures = pd.DataFrame([{"machineID": 1, "datetime": dates[5], "failure": "comp1"}])
    frames = {"PdM_telemetry.csv": telemetry, "PdM_machines.csv": machines,
        "PdM_errors.csv": errors, "PdM_maint.csv": maint, "PdM_failures.csv": failures}
    result = build_daily_table(frames)
    assert len(result) == 10
    assert "fail_7d" in result
    assert result.loc[result.date == dates[0], "fail_7d"].iloc[0] == 1
    assert "failure" not in result.columns
