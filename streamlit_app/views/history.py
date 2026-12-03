import pandas as pd
import streamlit as st

import agents
import db
import shared

user = shared.current_user()
scope = shared.scope_user_id(user)

st.title("Scan history")

rows = db.list_scans(scope)
if not rows:
    st.info("Nothing here yet. Run a scan first.")
    st.stop()

df = pd.DataFrame(rows)
f1, f2, f3 = st.columns([2, 1, 2])
verdicts = f1.multiselect("Verdict", ["DEEPFAKE", "SUSPICIOUS", "AUTHENTIC"], default=["DEEPFAKE", "SUSPICIOUS", "AUTHENTIC"])
media = f2.multiselect("Type", ["IMAGE", "VIDEO"], default=["IMAGE", "VIDEO"])
text = f3.text_input("Search file name or scan ID")

view = df[df["verdict"].isin(verdicts) & df["media_type"].isin(media)]
if text:
    view = view[view["file_name"].str.contains(text, case=False, regex=False) | view["id"].str.contains(text, case=False, regex=False)]

st.dataframe(view[["created_at", "id", "file_name", "media_type", "verdict", "risk_score", "confidence", "needs_review", "owner"]],
             hide_index=True)
st.download_button("Export these scans (CSV)", view.to_csv(index=False), file_name="sentinel_scans.csv", mime="text/csv")

if view.empty:
    st.stop()

st.divider()
scan_id = st.selectbox("Open a scan", view["id"].tolist(),
                       format_func=lambda i: f"{i}  ·  {view.loc[view['id'] == i, 'file_name'].iloc[0]}")
res = db.get_scan(scan_id)
st.subheader(res["file_name"])
st.caption(f"Scanned by {res['owner']} on {res['created_at']} UTC")
shared.render_result(res, key=scan_id)

if st.checkbox("Show where the model looked (heatmap)", key=f"cam_{scan_id}"):
    data = db.get_evidence(scan_id)
    crop, heat, class_idx = agents.explain(shared.get_detector(), data, res["file_name"], res)
    a, b = st.columns(2)
    a.image(crop, caption="Analysed region", width=300)
    b.image(heat, caption=f"Heatmap for the '{('fake', 'real')[class_idx]}' decision (warm = most influence)", width=300)
