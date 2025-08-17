import io
import pandas as pd
import pdfplumber
import chardet

def _read_csv_bytes(data: bytes) -> pd.DataFrame:
    enc = chardet.detect(data).get("encoding") or "utf-8"
    buf = io.StringIO(data.decode(enc, errors="replace"))
    try:
        return pd.read_csv(buf, sep=None, engine="python")
    except Exception:
        buf.seek(0)
        return pd.read_csv(buf)

def load_data(path_or_bytes, name_hint: str | None = None) -> pd.DataFrame:
    if isinstance(path_or_bytes, (bytes, bytearray)):
        name = (name_hint or "").lower()
        data = bytes(path_or_bytes)
    else:
        name = str(path_or_bytes).lower()
        with open(path_or_bytes, "rb") as f:
            data = f.read()

    if name.endswith(".csv"):
        return _read_csv_bytes(data)
    if name.endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(data), engine="openpyxl")
    if name.endswith(".pdf"):
        tables = []
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page in pdf.pages:
                for t in page.extract_tables():
                    if t and len(t) > 1:
                        tables.append(pd.DataFrame(t[1:], columns=t[0]))
        if not tables:
            raise ValueError("No tables found in PDF.")
        df = pd.concat(tables, ignore_index=True)
        for c in df.columns:
            if df[c].dtype == object:
                s = df[c].astype(str).str.replace("\u00a0", " ", regex=False)
                s = s.str.replace(",", "", regex=False).str.replace("$", "", regex=False).str.replace("%", "", regex=False)
                df[c] = s.str.strip()
        return df
    raise ValueError("Unsupported file type. Use CSV, XLSX, or PDF.")
