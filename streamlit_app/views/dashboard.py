import pandas as pd
import streamlit as st

import db
import shared

user = shared.current_user()
scope = shared.scope_user_id(user)

st.title("Mission control")
st.caption("All scans" if scope is None else "Your scans")

stats = db.stats(scope)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total scans", stats["TOTAL"])
c2.metric("Deepfakes detected", stats.get("DEEPFAKE", 0))
c3.metric("Suspicious", stats.get("SUSPICIOUS", 0))
c4.metric("Authentic", stats.get("AUTHENTIC", 0))

rows = db.list_scans(scope, limit=200)
if not rows:
    st.info("No scans yet. Open **Scanner** and analyse your first file.")
    st.stop()

df = pd.DataFrame(rows)
left, right = st.columns(2)
with left:
    st.subheader("Verdicts")
    st.bar_chart(df["verdict"].value_counts())
with right:
    st.subheader("Risk score of recent scans")
    st.line_chart(df.sort_values("created_at").set_index("created_at")["risk_score"])

st.subheader("Recent scans")
st.dataframe(
    df[["created_at", "id", "file_name", "media_type", "verdict", "risk_score", "confidence", "needs_review", "owner"]].head(15),
    hide_index=True,
)
