"""Load and validate the training data. Bad data must stop the pipeline, loudly."""
import pandas as pd

# Pre defined data validation rules
SCHEMA = {
    "timestamp":     ("datetime", None, None, 0.0),
    "week":          ("int", -52, 52, 0.0),
    "machine_id":    ("str", None, None, 0.0),
    "line":          ("str", None, None, 0.0),
    "vibration":     ("float", 0.0, 15.0, 0.0),
    "vib_trend_7d":  ("float", -5.0, 5.0, 0.0),
    "temp_c":        ("float", 20.0, 95.0, 0.0),
    "pressure_bar":  ("float", 3.0, 9.0, 0.02),
    "throughput":    ("float", 200.0, 700.0, 0.0),
    "age_years":     ("int", 0, 40, 0.0),
    "label_fail_7d": ("int", 0, 1, 0.0),
}


class DataValidationError(ValueError):
    """Raised when a dataset breaks the schema. Carries every problem found."""

    def __init__(self, problems):
        self.problems = problems
        super().__init__("data validation failed:\n  - " + "\n  - ".join(problems))


def load(path):
    return pd.read_csv(path, parse_dates=["timestamp"])


def validate(df, schema=SCHEMA, require_target=True):
    """Return the DataFrame unchanged if valid, else raise
    DataValidationError listing ALL problems."""

    # Store all identified validation problems
    problems = []

    # 1. Identify required columns
    # Skip the target column during batch prediction
    cols = {
        c: s for c, s in schema.items()
        if require_target or c != "label_fail_7d"
    }

    # 2. Check for missing columns
    missing = [c for c in cols if c not in df.columns]

    if missing:
        problems.append(f"missing columns: {missing}")

    # 3. Check whether the dataset is empty
    if df.empty:
        problems.append("empty dataset")

    # 4. Validate each available column
    for col, (kind, lo, hi, max_null) in cols.items():

        # Skip missing columns already reported
        if col not in df.columns:
            continue

        # Check the percentage of missing values
        null_rate = df[col].isna().mean()

        # Check whether missing values exceed the allowed limit
        if null_rate > max_null:
            problems.append(
                f"{col}: {null_rate:.1%} missing "
                f"(limit {max_null:.1%})"
        )

        # Validate numeric columns
        if kind in ("int", "float"):

            numeric = pd.to_numeric(df[col], errors="coerce")

            # Identify non-numeric values
            invalid = df[col].notna() & numeric.isna()

            if invalid.any():
                problems.append(f"{col}: non-numeric values")

            # Check whether values exceed the permitted range
            if lo is not None and hi is not None:

                outside = (numeric < lo) | (numeric > hi)

                if outside.any():
                    problems.append(
                        f"{col}: values outside [{lo}, {hi}] "
                        f"(min {numeric.min():.2f}, "
                        f"max {numeric.max():.2f})"
                    )

    # 5. Check duplicate timestamp and machine ID combinations
    if "timestamp" in df.columns and "machine_id" in df.columns:

        duplicates = df.duplicated(
            subset=["timestamp", "machine_id"]
        )

        if duplicates.any():
            problems.append(
                f"duplicate (timestamp, machine_id) rows: "
                f"{duplicates.sum()}"
            )

    # 6. Raise a single error containing all validation problems
    if problems:
        raise DataValidationError(problems)

    # 7. Return the original DataFrame if all checks pass
    return df
