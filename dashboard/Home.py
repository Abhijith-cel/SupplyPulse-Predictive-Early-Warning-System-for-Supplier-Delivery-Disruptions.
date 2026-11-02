"""Streamlit dashboard entry point.  Run:  python -m streamlit run dashboard/Home.py"""
import sys
from pathlib import Path

# Make the project root importable (so `app.core...` resolves to the backend package)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests
import streamlit as st

from app.core.config import get_settings

st.set_page_config(page_title="SupplyPulse", page_icon="📦", layout="wide")
st.title("📦 SupplyPulse")
st.caption("Predictive Early-Warning System for Supplier Delivery Disruptions and Inventory Shortage Risk")

api_url = get_settings().API_URL
try:
    data = requests.get(f"{api_url}/health", timeout=5).json()
except requests.RequestException:
    data = None

st.subheader("System status")
if data is None:
    st.error(f"Cannot reach the API at {api_url}. Start it with: python -m app.main")
elif data["status"] != "ok":
    st.warning("API is running but the database is unavailable.")
else:
    st.success("API and database are connected.")
    items = list(data["counts"].items())
    for row in (items[:4], items[4:]):
        cols = st.columns(4)
        for col, (name, n) in zip(cols, row):
            col.metric(name.replace("_", " ").title(), f"{n:,}")
    if data["counts"].get("suppliers", 0) == 0:
        st.info("Database is empty. Run: python -m data.generate_data")
st.sidebar.info("Step 3: forecasting added. Use the pages in the sidebar.")
