"""Run the TrustCredit dashboard with Streamlit."""
from importlib.metadata import PackageNotFoundError

import streamlit as st

st.set_page_config(page_title="TrustCredit", page_icon=":material/monitoring:", layout="wide")

with st.sidebar:
    st.header("TrustCredit")
    st.caption("Credit risk research prototype")

page = st.navigation([
    st.Page("pages/overview.py", title="Portfolio Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/assessment.py", title="Customer Risk Assessment", icon=":material/person_search:", url_path="assessment"),
    st.Page("pages/recourse.py", title="Counterfactual Recourse", icon=":material/tune:", url_path="recourse"),
    st.Page("pages/experiments.py", title="Experiments and Fairness", icon=":material/analytics:", url_path="experiments"),
])

try:
    page.run()
except (OSError, PackageNotFoundError, RuntimeError, ValueError) as exc:
    st.error("This page could not load. See the README for the required environment and artifact checks.")
    st.caption(str(exc))
