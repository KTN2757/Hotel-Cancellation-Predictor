import pandas as pd


def load_data(path):
    df = pd.read_csv(path)
    return df


def validate_data(df, features, target):
    if df is None:
        return ["DataFrame is None."]

    issues = []
    required_columns = features + [target]
    if df.empty:
        issues.append("DataFrame has no rows")

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        issues.append(f"Missing required columns: {missing}")

    duplicates = df.columns[df.columns.duplicated()].tolist()
    if duplicates:
        issues.append(f"Duplicate column names: {duplicates}")

    present = [col for col in required_columns if col in df.columns]
    null_counts = df[present].isna().sum()
    null_counts = null_counts[null_counts > 0]
    if not null_counts.empty:
        issues.append(f"Null values in required columns: {
                      null_counts.to_dict()}")

    return issues or ["No basic issues found"]


if __name__ == "__main__":
    import config as cf

    df = load_data(cf.data_path)
    print(validate_data(df, cf.feature_list, cf.target_column))
