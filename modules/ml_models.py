import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

def linear_regression(df: pd.DataFrame, y: str, X: list[str]):
    d = df.dropna(subset=[y] + X).copy()
    if d.empty: raise ValueError("No data after dropna.")
    Y = d[y].to_numpy()
    Xmat = d[X].to_numpy()
    lr = LinearRegression().fit(Xmat, Y)
    coefs = dict(zip(X, lr.coef_.tolist()))
    r2 = float(lr.score(Xmat, Y))
    return {"r2": r2, "intercept": float(lr.intercept_), "coefs": coefs}
