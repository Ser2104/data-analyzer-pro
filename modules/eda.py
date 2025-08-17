import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

def profile(df: pd.DataFrame):
    return df.describe(include="all").transpose()

def freedman_diaconis_bins(x):
    x = x[~np.isnan(x)]
    if len(x) < 2: return 10
    q75, q25 = np.percentile(x, [75, 25]); iqr = q75 - q25
    if iqr <= 0: return 20
    bw = 2 * iqr / (len(x) ** (1/3))
    if bw <= 0: return 20
    return int(max(10, min(np.ceil((x.max()-x.min())/bw), 100)))

def fig_hist(vals, title, xlabel):
    bins = freedman_diaconis_bins(vals)
    fig = plt.figure(figsize=(10,6), dpi=160); ax = fig.gca()
    counts, _, _ = ax.hist(vals, bins=bins)
    mean_v = float(np.nanmean(vals)); med_v = float(np.nanmedian(vals))
    ax.axvline(mean_v, linestyle="--", linewidth=2); ax.axvline(med_v, linestyle=":", linewidth=2)
    ymax = counts.max() if len(counts) else 1
    ax.text(mean_v, ymax*.95, f"mean: {mean_v:,.2f}", rotation=90, va="top")
    ax.text(med_v, ymax*.90, f"median: {med_v:,.2f}", rotation=90, va="top")
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel("Frequency")
    ax.grid(True, alpha=.3); ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.tight_layout(); return fig
