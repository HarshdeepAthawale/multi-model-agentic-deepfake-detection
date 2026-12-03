import hashlib

import pandas as pd
import streamlit as st

import db
import shared

user = shared.current_user()
scope = shared.scope_user_id(user)

st.title("Evidence vault")
st.caption("Every scanned file is stored with its SHA-256 fingerprint. Verifying recomputes the hash of the "
           "stored copy and compares it with the fingerprint recorded at scan time.")

rows = db.list_scans(scope)
if not rows:
    st.info("The vault is empty. Scanned files appear here automatically.")
    st.stop()

df = pd.DataFrame(rows)
df["sha256 (first 16)"] = df["sha256"].str[:16]
df["size KB"] = (df["size_bytes"] / 1024).round(0)
st.dataframe(df[["created_at", "id", "file_name", "media_type", "verdict", "size KB", "sha256 (first 16)", "owner"]],
             hide_index=True)

scan_id = st.selectbox("Select an item", df["id"].tolist(),
                       format_func=lambda i: f"{i}  ·  {df.loc[df['id'] == i, 'file_name'].iloc[0]}")
item = db.get_scan(scan_id)
data = db.get_evidence(scan_id)

st.code(f"recorded SHA-256: {item['sha256']}")
c1, c2 = st.columns(2)
if c1.button("Verify integrity"):
    if data is None:
        st.error("The stored file is missing.")
    elif hashlib.sha256(data).hexdigest() == item["sha256"]:
        st.success("Verified: the stored file matches its fingerprint exactly.")
    else:
        st.error("MISMATCH: the stored file has changed since it was scanned.")
    db.audit(user["id"], "vault_verify", scan_id)
if data is not None:
    c2.download_button("Download original file", data, file_name=item["file_name"], key=f"orig_{scan_id}")
