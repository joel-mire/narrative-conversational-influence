import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import cohen_kappa_score, f1_score, mean_squared_error, mean_absolute_error
from scipy.stats import spearmanr, kendalltau


def sample_flat(raw_df: pl.DataFrame, seed: int = 42) -> pl.DataFrame:
    """Sample one child per parent; return flat (long) DataFrame."""
    one_child = (
        raw_df.filter(pl.col("function") == "child")
        .sample(fraction=1.0, shuffle=True, seed=seed)
        .group_by("parent_id")
        .first()
        .select(raw_df.columns)
    )
    return pl.concat([raw_df.filter(pl.col("function") != "child"), one_child])


def sample_and_pair(raw_df: pl.DataFrame, seed: int = 42) -> pl.DataFrame:
    """Sample one child per parent and return a wide paired DataFrame.

    Columns are prefixed with 'parent_' or 'child_'. The join key is
    parent_id = child_parent_id (the long-format parent_id field on child rows).
    """
    sampled = sample_flat(raw_df, seed=seed)

    cols = raw_df.columns
    parents  = sampled.filter(pl.col("function") == "parent").rename({c: f"parent_{c}" for c in cols})
    children = sampled.filter(pl.col("function") == "child").rename({c: f"child_{c}" for c in cols})

    return parents.join(children, left_on="parent_id", right_on="child_parent_id", how="inner")


def load_annotations(path, exclude_round1: bool = True) -> pd.DataFrame:
    """Load human annotation CSV and map categoricals to numeric.

    Returns only rows with a non-null stance annotation. Adds columns:
    - human_stance: counter/neutral/support → -1/0/1
    - human_emp_aff, human_emp_cog: negated/absent/present → -1/0/1
    - human_emp: sum of aff + cog
    """
    stance_map = {"counter": -1, "neutral": 0, "support": 1}
    emp_map    = {"negated": -1, "absent": 0, "present": 1}

    df = pd.read_csv(path)
    if exclude_round1:
        df = df[df["annotation_round"] != "round1"].reset_index(drop=True)

    df["human_stance"]  = df["ann1_stance"].map(stance_map)
    df["human_emp_aff"] = df["ann1_emp_aff"].map(emp_map)
    df["human_emp_cog"] = df["ann1_emp_cog"].map(emp_map)
    df["human_emp"]     = df["human_emp_aff"] + df["human_emp_cog"]

    return df.dropna(subset=["human_stance"]).copy()


def compute_metrics(ann, pred, include_f1: bool = False) -> dict:
    ann  = np.array(ann,  dtype=int)
    pred = np.array(pred, dtype=int)
    return {
        "kappa (quadratic)": cohen_kappa_score(ann, pred, weights="quadratic"),
        "spearman":          spearmanr(ann, pred).statistic,
        "kendall tau":       kendalltau(ann, pred).statistic,
        "MAE":               mean_absolute_error(ann, pred),
        "RMSE":              np.sqrt(mean_squared_error(ann, pred)),
        **( {"macro F1": f1_score(ann, pred, average="macro")} if include_f1 else {} ),
    }


def make_latex_table(metrics_df: pd.DataFrame, rows_spec: list, caption: str, label: str, agreement_only: bool = False) -> str:
    """Generate a booktabs LaTeX table from a metrics DataFrame.

    metrics_df: indexed by the original label strings used in rows_spec.
    rows_spec: list of (orig_index_label, short_label, section_header_or_None).
    """
    col_fmt = "lrrr" if agreement_only else "lrrrrr"
    header = f"& $\\kappa$ & $\\rho$ & $\\tau$ \\\\\n" if agreement_only else f"& $\\kappa$ & $\\rho$ & $\\tau$ & MAE & RMSE \\\\\n"
    latex = (
        "\\begin{table}[t]\n"
        "\\centering\n"
        "\\small\n"
        f"\\begin{{tabular}}{{{col_fmt}}}\n"
        "\\toprule\n"
        + header +
        "\\midrule\n"
    )

    for orig_label, short_label, section_header in rows_spec:
        if section_header:
            latex += section_header + "\n"
        row = metrics_df.loc[orig_label]
        row_str = (
            f"\\enspace {short_label} & "
            f"{row['kappa (quadratic)']:.2f} & "
            f"{row['spearman']:.2f} & "
            f"{row['kendall tau']:.2f}"
        )
        if not agreement_only:
            row_str += f" & {row['MAE']:.2f} & {row['RMSE']:.2f}"
        latex += row_str + " \\\\\n"

    latex += (
        "\\bottomrule\n"
        "\\end{tabular}\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\end{table}"
    )
    return latex
