import io
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import StrMethodFormatter
import streamlit as st
import pdfplumber
import chardet
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.seasonal import seasonal_decompose
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader

st.set_page_config(page_title="Data Analyzer Pro", layout="wide")

def detect_numeric_cols(df):
    return df.select_dtypes(include=[np.number]).columns.tolist()

def detect_date_cols(df):
    out = {}
    for c in df.columns:
        s = pd.to_datetime(df[c], errors="coerce", infer_datetime_format=True)
        if s.notna().sum() >= max(10, int(0.3 * len(s))):
            out[c] = s
    return out

def freedman_diaconis_bins(x):
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return 10
    q75, q25 = np.percentile(x, [75, 25])
    iqr = q75 - q25
    if iqr <= 0:
        return 20
    bw = 2 * iqr / (len(x) ** (1 / 3))
    if bw <= 0:
        return 20
    bins = int(np.ceil((x.max() - x.min()) / bw))
    return max(10, min(bins, 100))

def plot_hist(vals, col):
    bins = freedman_diaconis_bins(vals)
    fig = plt.figure(figsize=(10, 6), dpi=160)
    ax = fig.gca()
    counts, edges, _ = ax.hist(vals, bins=bins)
    mean_v = float(np.nanmean(vals))
    median_v = float(np.nanmedian(vals))
    ax.axvline(mean_v, linestyle="--", linewidth=2)
    ax.axvline(median_v, linestyle=":", linewidth=2)
    ymax = counts.max() if counts.size else 1
    ax.text(mean_v, ymax * 0.95, f"mean: {mean_v:,.2f}", ha="left", va="top", rotation=90)
    ax.text(median_v, ymax * 0.90, f"median: {median_v:,.2f}", ha="left", va="top", rotation=90)
    ax.set_title(f"Histogram: {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Frequency")
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.tight_layout()
    return fig

def plot_box(vals, col):
    fig = plt.figure(figsize=(6, 6), dpi=160)
    ax = fig.gca()
    ax.boxplot(vals.dropna(), vert=True, notch=False, whis=1.5)
    ax.set_title(f"Box plot: {col}")
    ax.set_ylabel(col)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig

def plot_scatter(x, y, xlabel, ylabel):
    fig = plt.figure(figsize=(10, 6), dpi=160)
    ax = fig.gca()
    ax.scatter(x, y, s=12)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() >= 3:
        lr = LinearRegression().fit(x[mask].reshape(-1,1), y[mask])
        yhat = lr.predict(x[mask].reshape(-1,1))
        ax.plot(x[mask], yhat, linewidth=2)
        r = np.corrcoef(x[mask], y[mask])[0,1]
        ax.text(0.02, 0.95, f"r={r:.3f}, R²={r**2:.3f}", transform=ax.transAxes, va="top")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig

def plot_corr(df_num):
    corr = df_num.corr(numeric_only=True)
    fig = plt.figure(figsize=(8, 6), dpi=160)
    ax = fig.gca()
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center", fontsize=8, color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Correlation matrix")
    fig.tight_layout()
    return fig

def plot_time_series(dates, y, yname):
    fig = plt.figure(figsize=(10, 6), dpi=160)
    ax = fig.gca()
    ax.plot(dates, y, linewidth=1.8, marker="o", markersize=2, label=yname)
    ma = pd.Series(y).rolling(window=7, min_periods=1).mean()
    ax.plot(dates, ma, linewidth=2.2, label="7-day MA")
    locator = mdates.AutoDateLocator()
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    ax.set_title(f"{yname} over time")
    ax.set_xlabel("Date")
    ax.set_ylabel(yname)
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.legend()
    fig.tight_layout()
    return fig

def build_monthly(dates, y, yname):
    d = pd.DataFrame({"Date": dates, "Y": y}).dropna()
    d["YearMonth"] = pd.to_datetime(d["Date"]).dt.to_period("M").astype(str)
    m = d.groupby("YearMonth", as_index=False)["Y"].mean().rename(columns={"Y": f"{yname}_mean"})
    return m

def fig_to_png_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=180)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()

def read_any_file(uploaded):
    name = (uploaded.name or "").lower()
    data = uploaded.read()
    if name.endswith(".csv"):
        enc = chardet.detect(data).get("encoding") or "utf-8"
        buf = io.StringIO(data.decode(enc, errors="replace"))
        try:
            df = pd.read_csv(buf, sep=None, engine="python")
        except Exception:
            buf.seek(0)
            df = pd.read_csv(buf)
        return df
    if name.endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(data))
    if name.endswith(".pdf"):
        tables = []
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page in pdf.pages:
                ts = page.extract_tables()
                for t in ts:
                    if t and len(t) > 1:
                        df = pd.DataFrame(t[1:], columns=t[0])
                        tables.append(df)
        if not tables:
            raise ValueError("No tables found in PDF.")
        df_all = pd.concat(tables, ignore_index=True)
        for c in df_all.columns:
            if df_all[c].dtype == object:
                s = df_all[c].astype(str).str.replace("\u00a0", " ", regex=False)
                s = s.str.replace(",", "", regex=False).str.replace("$", "", regex=False).str.replace("%", "", regex=False)
                df_all[c] = s.str.strip()
        return df_all
    raise ValueError("Unsupported file type. Upload CSV, XLSX, or PDF.")

def generate_pdf_report(df, ycol=None, dcol=None):
    styles = getSampleStyleSheet()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter)
    story = []
    story.append(Paragraph("Data Analyzer Pro – Report", styles["Title"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(f"Rows: {len(df)} | Columns: {len(df.columns)}", styles["Normal"]))
    story.append(Spacer(1, 6))
    head = df.head(10)
    table_data = [head.columns.tolist()] + head.astype(str).values.tolist()
    t = Table(table_data, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#2b6cb0")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.whitesmoke),
        ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("ALIGN", (0,0), (-1,-1), "CENTER"),
    ]))
    story.append(t)
    story.append(Spacer(1, 12))
    desc = df.describe(include="all").transpose().reset_index().rename(columns={"index":"column"})
    desc = desc.fillna("")
    desc_small = desc.iloc[:15]
    table_desc = [desc_small.columns.tolist()] + desc_small.astype(str).values.tolist()
    td = Table(table_desc, repeatRows=1)
    td.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#4a5568")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.whitesmoke),
        ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
    ]))
    story.append(Paragraph("Summary statistics", styles["Heading2"]))
    story.append(td)
    story.append(Spacer(1, 12))
    num_cols = detect_numeric_cols(df)
    if ycol is None and num_cols:
        ycol = num_cols[0]
    if ycol in df.columns:
        vals = pd.to_numeric(df[ycol], errors="coerce").dropna()
        if not vals.empty:
            fig_h = plot_hist(vals.to_numpy(), ycol)
            img_h = Image(ImageReader(io.BytesIO(fig_to_png_bytes(fig_h))), width=450, height=260)
            story.append(Paragraph(f"Distribution – {ycol}", styles["Heading2"]))
            story.append(img_h)
            story.append(Spacer(1, 12))
            fig_b = plot_box(vals, ycol)
            img_b = Image(ImageReader(io.BytesIO(fig_to_png_bytes(fig_b))), width=350, height=260)
            story.append(img_b)
            story.append(Spacer(1, 12))
    if dcol in df.columns:
        dates = pd.to_datetime(df[dcol], errors="coerce")
        if dates.notna().sum() > 1 and (ycol in df.columns):
            y = pd.to_numeric(df[ycol], errors="coerce")
            mask = dates.notna() & y.notna()
            if mask.sum() > 1:
                fig_t = plot_time_series(dates[mask], y[mask], ycol)
                img_t = Image(ImageReader(io.BytesIO(fig_to_png_bytes(fig_t))), width=450, height=260)
                story.append(Paragraph("Time series", styles["Heading2"]))
                story.append(img_t)
                story.append(Spacer(1, 12))
    if len(num_cols) >= 2:
        fig_c = plot_corr(df[num_cols])
        img_c = Image(ImageReader(io.BytesIO(fig_to_png_bytes(fig_c))), width=450, height=320)
        story.append(Paragraph("Correlation matrix", styles["Heading2"]))
        story.append(img_c)
        story.append(Spacer(1, 12))
    doc.build(story)
    buf.seek(0)
    return buf

st.title("Data Analyzer Pro")

with st.sidebar:
    st.header("Upload")
    f = st.file_uploader("CSV, XLSX, or PDF with tables", type=["csv","xlsx","pdf"])

if not f:
    st.info("Upload a file to begin.")
    st.stop()

try:
    df = read_any_file(f)
except Exception as e:
    st.error(f"Failed to read file: {e}")
    st.stop()

st.success(f"Rows: {len(df)} | Columns: {len(df.columns)}")
st.dataframe(df.head(20), use_container_width=True)

num_cols = detect_numeric_cols(df)
date_map = detect_date_cols(df)

col_left, col_right = st.columns(2)
with col_left:
    ycol = st.selectbox("Numeric column", num_cols) if num_cols else None
with col_right:
    dcol = st.selectbox("Date column", list(date_map.keys())) if date_map else None

tabs = st.tabs(["Overview", "Distributions", "Relationships", "Time Series", "Pivot", "Report"])

with tabs[0]:
    summary = df.describe(include="all").transpose()
    st.dataframe(summary, use_container_width=True)
    buff = io.BytesIO()
    summary.to_csv(buff); buff.seek(0)
    st.download_button("Download summary.csv", buff, file_name="summary.csv", mime="text/csv")

with tabs[1]:
    if ycol:
        vals = pd.to_numeric(df[ycol], errors="coerce").dropna().to_numpy()
        if vals.size:
            st.pyplot(plot_hist(vals, ycol), clear_figure=True)
            st.pyplot(plot_box(pd.Series(vals), ycol), clear_figure=True)
        else:
            st.warning("Selected column has no numeric data.")
    else:
        st.info("Select a numeric column.")

with tabs[2]:
    if len(num_cols) >= 2:
        xcol = st.selectbox("X", num_cols, index=0, key="xcol")
        y2 = st.selectbox("Y", [c for c in num_cols if c != xcol], index=0, key="ycol2")
        xv = pd.to_numeric(df[xcol], errors="coerce").to_numpy()
        yv = pd.to_numeric(df[y2], errors="coerce").to_numpy()
        st.pyplot(plot_scatter(xv, yv, xcol, y2), clear_figure=True)
        st.pyplot(plot_corr(df[num_cols]), clear_figure=True)
    else:
        st.info("Need at least two numeric columns.")

with tabs[3]:
    if ycol and dcol:
        dates = date_map[dcol]
        y = pd.to_numeric(df[ycol], errors="coerce")
        mask = dates.notna() & y.notna()
        if mask.sum() > 1:
            st.pyplot(plot_time_series(dates[mask], y[mask], ycol), clear_figure=True)
            m = build_monthly(dates, y, ycol)
            st.dataframe(m, use_container_width=True)
            b2 = io.BytesIO(); m.to_csv(b2, index=False); b2.seek(0)
            st.download_button("Download monthly.csv", b2, file_name="monthly.csv", mime="text/csv")
        else:
            st.warning("Not enough data points for time series.")
    else:
        st.info("Select a numeric and a date column.")

with tabs[4]:
    cats = df.select_dtypes(exclude=[np.number]).columns.tolist()
    nums = df.select_dtypes(include=[np.number]).columns.tolist()
    if nums:
        group_cols = st.multiselect("Group by columns", cats)
        val_col = st.selectbox("Value column", nums)
        agg = st.selectbox("Aggregation", ["mean","sum","max","min","count"])
        if group_cols:
            pt = df.groupby(group_cols, as_index=False)[val_col].agg(agg)
            st.dataframe(pt, use_container_width=True)
            bufp = io.BytesIO(); pt.to_csv(bufp, index=False); bufp.seek(0)
            st.download_button("Download pivot.csv", bufp, file_name="pivot.csv", mime="text/csv")
    else:
        st.info("Need at least one numeric column.")

with tabs[5]:
    st.write("Generate a PDF report with tables and charts based on your current selections.")
    if st.button("Export to PDF report"):
        pdf_buf = generate_pdf_report(df, ycol=ycol, dcol=dcol if dcol else None)
        st.download_button("Download report.pdf", pdf_buf, file_name="report.pdf", mime="application/pdf")

