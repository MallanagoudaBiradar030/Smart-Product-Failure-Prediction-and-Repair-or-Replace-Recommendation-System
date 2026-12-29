"""Leakage-aware daily feature engineering."""
import numpy as np
import pandas as pd

SENSORS = ("volt", "rotate", "pressure", "vibration")
COMPONENTS = ("comp1", "comp2", "comp3", "comp4")

def build_daily_table(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    telemetry = frames["PdM_telemetry.csv"].copy()
    telemetry["date"] = telemetry["datetime"].dt.floor("D")
    agg = {s: ["mean", "std"] for s in SENSORS}
    daily = telemetry.groupby(["machineID", "date"]).agg(agg)
    daily.columns = [f"{sensor}_{stat}" for sensor, stat in daily.columns]
    daily = daily.reset_index().sort_values(["machineID", "date"])
    daily[SENSORS] = daily[SENSORS] if all(s in daily for s in SENSORS) else daily[[f"{s}_mean" for s in SENSORS]].to_numpy()
    for sensor in SENSORS:
        daily[f"{sensor}_7d"] = daily.groupby("machineID")[f"{sensor}_mean"].transform(
            lambda x: x.rolling(7, min_periods=1).mean())
    machines = frames["PdM_machines.csv"][["machineID", "model", "age"]].drop_duplicates("machineID")
    daily = daily.merge(machines, on="machineID", how="left")

    errors = frames["PdM_errors.csv"].copy()
    errors["date"] = errors["datetime"].dt.floor("D")
    error_daily = errors.groupby(["machineID", "date"]).size().rename("errors_1d").reset_index()
    daily = daily.merge(error_daily, on=["machineID", "date"], how="left")
    daily["errors_1d"] = daily["errors_1d"].fillna(0)
    daily["errors_7d"] = daily.groupby("machineID")["errors_1d"].transform(
        lambda x: x.rolling(7, min_periods=1).sum())

    maint = frames["PdM_maint.csv"].copy().sort_values("datetime")
    # Component replacement dates are carried forward per machine and component.
    for comp in COMPONENTS:
        events = maint.loc[maint["comp"] == comp, ["machineID", "datetime"]].copy()
        events = events.rename(columns={"datetime": f"last_{comp}"})
        daily = pd.merge_asof(
            daily.sort_values("date"), events.sort_values(f"last_{comp}"),
            left_on="date", right_on=f"last_{comp}", by="machineID",
            direction="backward")
        daily[f"days_since_{comp}"] = (
            daily["date"] - daily[f"last_{comp}"].dt.floor("D")).dt.days
        daily[f"days_since_{comp}"] = daily[f"days_since_{comp}"].fillna(365).clip(lower=0)
        daily = daily.drop(columns=[f"last_{comp}"])

    failures = frames["PdM_failures.csv"].copy()
    failures["date"] = failures["datetime"].dt.floor("D")
    failure_dates = failures.groupby("machineID")["date"].apply(
        lambda x: np.sort(x.dropna().values)).to_dict()
    def target(row):
        dates = failure_dates.get(row.machineID, np.array([], dtype="datetime64[ns]"))
        start = np.datetime64(row.date + pd.Timedelta(days=1))
        end = np.datetime64(row.date + pd.Timedelta(days=7))
        return int(np.any((dates >= start) & (dates <= end)))
    daily["fail_7d"] = daily.apply(target, axis=1)
    daily = daily.replace([np.inf, -np.inf], np.nan)
    return daily.sort_values(["date", "machineID"]).reset_index(drop=True)

def feature_columns(table: pd.DataFrame) -> list[str]:
    excluded = {"machineID", "date", "fail_7d"}
    return [c for c in table.columns if c not in excluded and not c.startswith("last_")]
