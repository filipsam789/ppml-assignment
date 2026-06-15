import os
import numpy as np
import pandas as pd
import scipy.stats

from common_data import load_bank_dataset

output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(output_dir, exist_ok=True)

categorical_columns = {"job", "marital", "education", "default", "housing", "loan",
                       "contact", "month", "day_of_week", "poutcome", "y"}


def sanitisation_demo(df):
    print("=" * 70)
    print("PART A - DATA SANITISATION OPERATIONS")
    print("=" * 70)

    sample_cols = ["age", "job", "marital", "education", "day_of_week", "contact", "y"]
    sample_idx = list(range(8))

    print("\n[1] SUPPRESSION - removing identifying / quasi-identifying columns")
    print("Sample BEFORE suppression:")
    print(df.loc[sample_idx, sample_cols].to_string(index=False))
    columns_to_drop = ["day_of_week", "contact"]
    suppressed = df.drop(columns=columns_to_drop)
    remaining_cols = [c for c in sample_cols if c not in columns_to_drop]
    print(f"\nDropped columns: {columns_to_drop}")
    print("Sample AFTER suppression (the dropped columns are gone):")
    print(suppressed.loc[sample_idx, remaining_cols].to_string(index=False))
    suppressed.loc[sample_idx, remaining_cols].to_csv(
        os.path.join(output_dir, "task4_sample_1_suppression.csv"), index=False)

    print("\n[2] GENERALISATION - replacing fine categories with coarser codes")
    generalised = suppressed.copy()
    print("Sample BEFORE generalisation (original text values):")
    print(generalised.loc[sample_idx, ["marital", "education"]].to_string(index=False))
    for col in ["marital", "education"]:
        unique_values = sorted(generalised[col].unique())
        label_mapping = {c: i for i, c in enumerate(unique_values)}
        generalised[col] = generalised[col].map(label_mapping)
    print("\nSample AFTER generalisation (now integer codes):")
    print(generalised.loc[sample_idx, ["marital", "education"]].to_string(index=False))
    generalised.loc[sample_idx, remaining_cols].to_csv(
        os.path.join(output_dir, "task4_sample_2_generalisation.csv"), index=False)

    print("\n[3] PERTURBATION - replacing values with random draws of the same distribution")
    perturbed = generalised.copy()
    num_records = len(perturbed)
    rng = np.random.default_rng(0)

    age_mean, age_std = scipy.stats.norm.fit(perturbed["age"].values)
    new_age = np.round(rng.normal(age_mean, age_std, size=num_records)).astype(int)
    new_age = np.clip(new_age, perturbed["age"].min(), perturbed["age"].max())

    marital_counts = perturbed["marital"].value_counts()
    new_marital = rng.choice(marital_counts.index.to_numpy(),
                             p=(marital_counts / marital_counts.sum()).to_numpy(), size=num_records)

    before_age = perturbed["age"].values.copy()
    before_marital = perturbed["marital"].values.copy()
    perturbed["age"] = new_age
    perturbed["marital"] = new_marital

    print("Sample BEFORE vs AFTER perturbation (same rows):")
    comparison = pd.DataFrame({
        "age_before": before_age[sample_idx],
        "age_after": new_age[sample_idx],
        "marital_before": before_marital[sample_idx],
        "marital_after": new_marital[sample_idx],
    })
    print(comparison.to_string(index=False))
    print(f"\nColumn statistics are preserved despite the row-level changes:")
    print(f"  mean age   before = {before_age.mean():.2f}   after = {new_age.mean():.2f}")
    print(f"  top marital code before = {pd.Series(before_marital).value_counts().index[0]}"
          f"   after = {pd.Series(new_marital).value_counts().index[0]}")
    perturbed.loc[sample_idx, remaining_cols].to_csv(
        os.path.join(output_dir, "task4_sample_3_perturbation.csv"), index=False)

    print("\nSaved one sample per technique:")
    print("  data/task4_sample_1_suppression.csv")
    print("  data/task4_sample_2_generalisation.csv")
    print("  data/task4_sample_3_perturbation.csv")


def get_spans(df, partition, categorical, scale=None):
    spans = {}
    for column in df.columns:
        if column in categorical:
            span = len(df[column][partition].unique())
        else:
            span = df[column][partition].max() - df[column][partition].min()
        if scale is not None:
            span = span / scale[column]
        spans[column] = span
    return spans


def split(df, partition, column, categorical):
    column_data = df[column][partition]
    if column in categorical:
        unique_values = column_data.unique()
        left_values = set(unique_values[:len(unique_values) // 2])
        right_values = set(unique_values[len(unique_values) // 2:])
        return column_data.index[column_data.isin(left_values)], column_data.index[column_data.isin(right_values)]
    median = column_data.median()
    return column_data.index[column_data < median], column_data.index[column_data >= median]


def partition_dataset(df, feature_columns, sensitive_column, scale, is_valid, categorical):
    finished_partitions = []
    partitions = [df.index]
    while partitions:
        partition = partitions.pop(0)
        spans = get_spans(df[feature_columns], partition, categorical, scale)
        for column, _ in sorted(spans.items(), key=lambda x: -x[1]):
            left_partition, right_partition = split(df, partition, column, categorical)
            if not is_valid(df, left_partition, sensitive_column) or not is_valid(df, right_partition, sensitive_column):
                continue
            partitions.extend((left_partition, right_partition))
            break
        else:
            finished_partitions.append(partition)
    return finished_partitions


def is_k_anonymous(df, partition, sensitive_column, k=3):
    return len(partition) >= k


def diversity(df, partition, column):
    return len(df[column][partition].unique())


def is_l_diverse(df, partition, sensitive_column, l=2):
    return diversity(df, partition, sensitive_column) >= l


def t_closeness(df, partition, column, global_freqs):
    partition_size = float(len(partition))
    max_distance = None
    value_counts = df.loc[partition].groupby(column)[column].agg("count")
    for value, count in value_counts.to_dict().items():
        distance = abs(count / partition_size - global_freqs[value])
        if max_distance is None or distance > max_distance:
            max_distance = distance
    return max_distance


def is_t_close(df, partition, sensitive_column, global_freqs, t_threshold=0.2):
    return t_closeness(df, partition, sensitive_column, global_freqs) <= t_threshold


def build_anonymized_dataset(df, partitions, feature_columns, sensitive_column, categorical):
    result_rows = []
    for partition in partitions:
        generalized_values = {}
        for column in feature_columns:
            if column in categorical:
                generalized_values[column] = ",".join(sorted(set(df.loc[partition, column].astype(str))))
            else:
                generalized_values[column] = round(df.loc[partition, column].mean(), 1)
        sensitive_counts = df.loc[partition].groupby(sensitive_column)[sensitive_column].count()
        for sensitive_value, count in sensitive_counts.items():
            if count == 0:
                continue
            new_row = dict(generalized_values)
            new_row[sensitive_column] = sensitive_value
            new_row["count"] = int(count)
            result_rows.append(new_row)
    return pd.DataFrame(result_rows)


def privacy_models_demo(df):
    print("\n" + "=" * 70)
    print("PART B - PRIVACY MODELS (k-anonymity / l-diversity / t-closeness)")
    print("=" * 70)
    df = df.copy()
    for column in categorical_columns:
        if column in df.columns:
            df[column] = df[column].astype("category")

    feature_columns = ["age", "campaign"]
    sensitive_column = "y"
    full_spans = get_spans(df, df.index, categorical_columns)

    k_anon_partitions = partition_dataset(
        df, feature_columns, sensitive_column, full_spans,
        lambda data, part, sens: is_k_anonymous(data, part, sens, k=3),
        categorical_columns
    )
    k_anon_df = build_anonymized_dataset(df, k_anon_partitions, feature_columns, sensitive_column, categorical_columns)
    print(f"\n[k-anonymity, k=3] {len(k_anon_partitions)} equivalence classes; {len(k_anon_df)} released rows.")
    print(k_anon_df.sort_values(feature_columns).head(8).to_string(index=False))

    l_diverse_partitions = partition_dataset(
        df, feature_columns, sensitive_column, full_spans,
        lambda data, part, sens: is_k_anonymous(data, part, sens, 3) and is_l_diverse(data, part, sens, 2),
        categorical_columns
    )
    l_diverse_df = build_anonymized_dataset(df, l_diverse_partitions, feature_columns, sensitive_column, categorical_columns)
    print(f"\n[l-diversity, l=2] {len(l_diverse_partitions)} equivalence classes; {len(l_diverse_df)} released rows.")
    print(l_diverse_df.sort_values(feature_columns).head(8).to_string(index=False))

    total = float(len(df))
    global_freqs = (df.groupby(sensitive_column)[sensitive_column].count() / total).to_dict()
    print(f"\nGlobal '{sensitive_column}' frequencies: "
          f"{ {key: round(val, 3) for key, val in global_freqs.items()} }")
    t_close_partitions = partition_dataset(
        df, feature_columns, sensitive_column, full_spans,
        lambda data, part, sens: is_k_anonymous(data, part, sens, 3) and is_t_close(data, part, sens, global_freqs, 0.2),
        categorical_columns
    )
    t_close_df = build_anonymized_dataset(df, t_close_partitions, feature_columns, sensitive_column, categorical_columns)
    print(f"\n[t-closeness, t=0.2] {len(t_close_partitions)} equivalence classes; {len(t_close_df)} released rows.")
    print(t_close_df.sort_values(feature_columns).head(8).to_string(index=False))

    k_anon_df.to_csv(os.path.join(output_dir, "task4_k_anonymous.csv"), index=False)
    print("\nSaved k-anonymous release -> data/task4_k_anonymous.csv")
    return len(k_anon_partitions), len(l_diverse_partitions), len(t_close_partitions)


if __name__ == "__main__":
    df = load_bank_dataset()
    sanitisation_demo(df)
    privacy_models_demo(df)
