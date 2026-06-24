import os
import pandas as pd
from pathlib import Path

DATA_PATH = os.environ.get(
    "PARKING_CSV",
    "/Users/rajvanshmalhotra/Downloads/jan to may police violation_anonymized791b166.csv",
)
OUTPUT_DIR = Path("outputs/pipeline/buckets")


def load_and_partition(
    data_path: str = DATA_PATH,
    output_dir: Path = OUTPUT_DIR,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        data_path,
        usecols=["id", "latitude", "longitude", "violation_type",
                 "created_datetime", "police_station", "junction_name",
                 "validation_status"],
        low_memory=False,
    )

    df = df.dropna(subset=["latitude", "longitude"])
    df = df[
        df["latitude"].between(12.80, 13.29) &
        df["longitude"].between(77.44, 77.77)
    ]

    df["created_datetime"] = pd.to_datetime(df["created_datetime"], utc=True, errors="coerce")
    df = df.dropna(subset=["created_datetime"])
    ist = df["created_datetime"].dt.tz_convert("Asia/Kolkata")
    df["bucket_weekday"] = ist.dt.weekday
    df["bucket_hour"] = ist.dt.hour

    df["has_junction"] = (
        df["junction_name"].notna() &
        (df["junction_name"].astype(str).str.strip() != "No Junction")
    )

    keep = ["latitude", "longitude", "has_junction", "police_station",
            "bucket_weekday", "bucket_hour"]
    df = df[keep]

    bucket_counts = {}
    for (weekday, hour), group in df.groupby(["bucket_weekday", "bucket_hour"]):
        fname = output_dir / f"w{int(weekday):01d}_h{int(hour):02d}.parquet"
        group[["latitude", "longitude", "has_junction", "police_station"]].to_parquet(
            fname, index=False
        )
        bucket_counts[(int(weekday), int(hour))] = len(group)

    return bucket_counts
