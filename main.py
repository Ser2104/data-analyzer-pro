from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import StrMethodFormatter

from modules import file_loader, data_cleaner, eda

DATA_PATH = Path("data") / "sales.csv"
OUTPUT_DIR = Path("output")
PLOTS_DIR = OUTPUT_DIR / "plots"

def ensure_dirs():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

def load_dataset():
    if DATA_PATH.exists():
        return file_loader.load_data(DATA_PATH)
    raise FileNotFoundError(f"Input not found: {DATA_PATH}")

def save_summary(df: pd.DataFrame):
    prof = eda.profile(df)
    prof.to_csv(OUTPUT_DIR / "summary.csv")

def plot_histograms(df: pd.DataFrame):
    num_cols = df.select_dtypes(include="number").columns.tolist()
    for col in num_cols:
        vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy()
        if vals.size == 0:
            continue
        fig = eda.fig_hist(vals, f"Histogram: {col}", col)
        fig.savefig(PLOTS_DIR / f"hist_{col}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

def detect_date_series(df: pd.DataFrame) -> tuple[str, pd.Series] | None:
    dates_map = data_cleaner.detect_dates(df)
    if not dates_map:
        return None
    key = list(dates_map.keys())[0]
    return key, dates_map[key]

def resample_and_plot(df: pd.DataFrame, date_series: pd.Series):
    ycols = df.select_dtypes(include="number").columns.tolist()
    if not ycols:
        return
    ycol = ycols[0]
    d = pd.DataFrame({"Date": date_series, "Y": pd.to_numeric(df[ycol], errors="coerce")}).dropna()
    if d.empty:
        return
    d = d.sort_values("Date")
    d["MA7"] = d["Y"].rolling(window=7, min_periods=1).mean()
    fig = plt.figure(figsize=(10, 6), dpi=180)
    ax = fig.gca()
    ax.plot(d["Date"], d["Y"], linewidth=1.6, marker="o", markersize=2, label=ycol)
    ax.plot(d["Date"], d["MA7"], linewidth=2.2, label="7-day MA")
    locator = mdates.AutoDateLocator()
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    ax.set_title(f"{ycol} over time")
    ax.set_xlabel("Date")
    ax.set_ylabel(ycol)
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"time_{ycol}.png", bbox_inches="tight")
    plt.close(fig)
    d_month = d.set_index("Date").resample("M").mean(numeric_only=True).dropna().reset_index()
    d_month.rename(columns={"Y": f"{ycol}_mean"}, inplace=True)
    d_month.to_csv(OUTPUT_DIR / "monthly_revenue.csv", index=False)

def main():
    ensure_dirs()
    df_raw = load_dataset()
    df_clean = data_cleaner.quick_clean(df_raw)
    save_summary(df_clean)
    plot_histograms(df_clean)
    date_info = detect_date_series(df_clean)
    if date_info:
        _, s = date_info
        resample_and_plot(df_clean, s)
    print("Done. Check the 'output' folder.")

if __name__ == "__main__":
    main()
