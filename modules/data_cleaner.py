import pandas as pd
import numpy as np

def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object:
            s = out[c].astype(str).str.strip().str.replace("\u00a0", " ", regex=False)
            s = s.str.replace(",", "", regex=False).str.replace("$", "", regex=False).str.replace("%", "", regex=False)
            out[c] = s
    for c in out.columns:
        num = pd.to_numeric(out[c], errors="coerce")
        if num.notna().mean() >= 0.6:
            out[c] = num
    return out

def detect_dates(df: pd.DataFrame) -> dict[str, pd.Series]:
    out = {}
    for c in df.columns:
        s = pd.to_datetime(df[c], errors="coerce", infer_datetime_format=True)
        if s.notna().sum() >= max(10, int(0.3*len(s))):
            out[c] = s
    return out

def quick_clean(df: pd.DataFrame, drop_dups=True, impute_num=True, impute_cat=True) -> pd.DataFrame:
    d = coerce_types(df)
    if drop_dups:
        d = d.drop_duplicates()
    if impute_num:
        for c in d.select_dtypes(include=[np.number]).columns:
            if d[c].isna().any():
                d[c] = d[c].fillna(d[c].median())
    if impute_cat:
        for c in d.select_dtypes(exclude=[np.number]).columns:
            if d[c].isna().any():
                mode = d[c].mode(dropna=True)
                if not mode.empty:
                    d[c] = d[c].fillna(mode.iloc[0])
    return d
