import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import List, Dict
import sys

# --------------------------------------------------
# Configuracion
# --------------------------------------------------

TECH_COLUMNS = ["__source_file"]
NUMERIC_DETECTION_THRESHOLD = 0.6   # para considerar columna numerica
CARDINALITY_THRESHOLD = 0.9
CARDINALITY_PENALTY = 5


# --------------------------------------------------
# Carga de datos
# --------------------------------------------------

def load_csvs(file_paths: List[str]) -> pd.DataFrame:
    dfs = []
    for path in file_paths:
        df = pd.read_csv(path)
        df["__source_file"] = Path(path).name
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


# --------------------------------------------------
# Inferencia de tipo numerico
# --------------------------------------------------

def numeric_ratio(series: pd.Series) -> float:
    non_null = series.dropna()
    if non_null.empty:
        return 0.0
    coerced = pd.to_numeric(non_null, errors="coerce")
    return coerced.notna().mean()


# --------------------------------------------------
# Metricas de calidad
# --------------------------------------------------

def calculate_null_metrics(df: pd.DataFrame) -> Dict:
    nulls_by_column = df.isna().sum().to_dict()
    total_nulls = int(df.isna().sum().sum())
    total_cells = df.shape[0] * df.shape[1]

    return {
        "nulls_by_column": nulls_by_column,
        "total_nulls": total_nulls,
        "null_percentage": total_nulls / total_cells if total_cells > 0 else 0
    }


def calculate_duplicates(df: pd.DataFrame) -> Dict:
    duplicate_rows = int(df.duplicated().sum())
    total_rows = len(df)

    return {
        "count": duplicate_rows,
        "percentage": duplicate_rows / total_rows if total_rows > 0 else 0
    }


def detect_type_issues(df: pd.DataFrame) -> List[Dict]:
    issues = []

    for col in df.columns:
        series = df[col]
        ratio = numeric_ratio(series)

        if ratio >= NUMERIC_DETECTION_THRESHOLD:
            coerced = pd.to_numeric(series, errors="coerce")
            invalid_count = coerced.isna().sum() - series.isna().sum()

            if invalid_count > 0:
                issues.append({
                    "column": col,
                    "expected_type": "numeric",
                    "invalid_values": int(invalid_count),
                    "numeric_ratio": round(ratio, 2)
                })

    return issues


def detect_cardinality_issues(
    df: pd.DataFrame,
    threshold: float = CARDINALITY_THRESHOLD
) -> List[Dict]:

    issues = []
    total_rows = len(df)

    for col in df.columns:
        if col in TECH_COLUMNS:
            continue

        if df[col].dtype == "object" or df[col].dtype == "int64":
            unique_ratio = df[col].nunique(dropna=True) / total_rows

            if unique_ratio >= threshold:
                issues.append({
                    "column": col,
                    "issue": "high_cardinality",
                    "unique_values": int(df[col].nunique()),
                    "unique_ratio": round(unique_ratio, 2)
                })

    return issues


# --------------------------------------------------
# Score
# --------------------------------------------------

def calculate_quality_score(
    null_percentage: float,
    duplicate_percentage: float,
    type_issues_count: int,
    cardinality_issues_count: int,
    total_columns: int
) -> int:

    base_score = 100
    null_penalty = null_percentage * 100
    dup_penalty = duplicate_percentage * 100
    type_penalty = (type_issues_count / max(1, total_columns)) * 40
    cardinality_penalty = cardinality_issues_count * CARDINALITY_PENALTY

    final_score = max(
        0,
        base_score
        - null_penalty
        - dup_penalty
        - type_penalty
        - cardinality_penalty
    )

    return int(round(final_score))


# --------------------------------------------------
# Main
# --------------------------------------------------

def run_quality_analysis(csv_files: List[str], output_dir: str = "output"):
    Path(output_dir).mkdir(exist_ok=True)

    df_raw = load_csvs(csv_files)
    df = df_raw.drop(columns=TECH_COLUMNS, errors="ignore")

    total_rows, total_columns = df.shape

    null_metrics = calculate_null_metrics(df)
    duplicates = calculate_duplicates(df)
    type_issues = detect_type_issues(df)
    cardinality_issues = detect_cardinality_issues(df)

    score = calculate_quality_score(
        null_metrics["null_percentage"],
        duplicates["percentage"],
        len(type_issues),
        len(cardinality_issues),
        total_columns
    )

    top_issues = []

    for issue in type_issues:
        top_issues.append(
            f"{issue['column']} has {issue['invalid_values']} non numeric values"
        )

    for issue in cardinality_issues:
        top_issues.append(
            f"{issue['column']} has high cardinality ({issue['unique_values']} unique values)"
        )

    json_report = {
        "overall_score": score,
        "total_rows": total_rows,
        "total_columns": total_columns,
        "nulls_by_column": null_metrics["nulls_by_column"],
        "duplicates": duplicates,
        "type_issues": type_issues,
        "cardinality_issues": cardinality_issues,
        "top_issues": top_issues[:5]
    }

    with open(f"{output_dir}/report.json", "w", encoding="utf-8") as f:
        json.dump(json_report, f, indent=2, ensure_ascii=False)

    summary = pd.DataFrame([
        ["Data Quality Score", score],
        ["Total Rows", total_rows],
        ["Total Columns", total_columns],
        ["Null Percentage", f"{int(null_metrics['null_percentage'] * 100)}%"],
        ["Duplicate Percentage", f"{int(duplicates['percentage'] * 100)}%"],
        ["Type Issues", len(type_issues)],
        ["Cardinality Issues", len(cardinality_issues)]
    ], columns=["Metric", "Value"])

    summary.to_csv(f"{output_dir}/report.csv", index=False)

    print("Data Quality Analysis completed")
    print(f"Score: {score}")
    print(f"Reports saved in: {output_dir}/")


# --------------------------------------------------
# CLI
# --------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python data_quality_analyzer.py file1.csv file2.csv")
        sys.exit(1)

    run_quality_analysis(sys.argv[1:])

