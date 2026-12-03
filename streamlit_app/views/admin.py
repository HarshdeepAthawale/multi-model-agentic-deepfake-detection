import onnxruntime
import pandas as pd
import streamlit as st

import db
import engine
import shared

user = shared.current_user()
persister = shared.setup()

st.title("Administration")
users_tab, audit_tab, health_tab = st.tabs(["Users", "Audit log", "System health"])

with users_tab:
    users = db.list_users()
    st.dataframe(pd.DataFrame(users), hide_index=True)
    st.markdown("**Change a user**")
    target = st.selectbox("User", users, format_func=lambda u: f"{u['email']}  ({u['role']}, {'active' if u['is_active'] else 'disabled'})")
    role = st.selectbox("Role", db.ROLES, index=db.ROLES.index(target["role"]))
    active = st.toggle("Account active", value=bool(target["is_active"]))
    if st.button("Apply", type="primary"):
        if target["id"] == user["id"] and (role != "admin" or not active):
            st.error("You cannot demote or disable your own account.")
        else:
            db.update_user(target["id"], role=role, is_active=active)
            db.audit(user["id"], "update_user", f"{target['email']} -> role={role}, active={active}")
            st.success("Updated.")
            st.rerun()

with audit_tab:
    st.dataframe(pd.DataFrame(db.list_audit()), hide_index=True)

with health_tab:
    c1, c2, c3 = st.columns(3)
    c1.metric("Model", "EfficientNet-B0")
    c2.metric("Model file", f"{engine.MODEL_PATH.stat().st_size / 1e6:.1f} MB")
    c3.metric("ONNX Runtime", onnxruntime.__version__)
    c4, c5, c6 = st.columns(3)
    c4.metric("Database size", f"{db.db_size_bytes() / 1024:.0f} KB")
    c5.metric("Users", db.user_count())
    c6.metric("Scans", db.stats()["TOTAL"])
    st.markdown("**Persistence (Cloudflare R2)**")
    st.write(persister.status)
    if persister.last_snapshot:
        st.caption(f"Last snapshot: {persister.last_snapshot}")
