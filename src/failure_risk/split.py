"""Split by time. Hourly readings from one machine are near-copies of each other,
so a random split leaks the answer into training and flatters the model."""


def time_split(df, week_col="week", validation_weeks=1):

    # STEP 1: Get unique weeks in chronological order
    weeks = sorted(df[week_col].unique())

    # STEP 2: Ensure sufficient weeks are available
    if len(weeks) <= validation_weeks:
        raise ValueError(
            f"need more than {validation_weeks} weeks, "
            f"got {len(weeks)}"
        )

    # STEP 3: Identify the starting week of validation
    cutoff = weeks[-validation_weeks]

    # STEP 4: Split historical and future data
    return df[df[week_col] < cutoff], df[df[week_col] >= cutoff]
