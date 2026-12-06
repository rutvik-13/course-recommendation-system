
"""Small helper functions used by the Streamlit interface."""
import pandas as pd

def money(value):
    if pd.isna(value) or value == "":
        return "Not available"
    return "₹{:,.0f}".format(float(value))

def safe_options(series):
    return sorted({x.strip() for x in series.fillna("").astype(str) if x.strip()})
