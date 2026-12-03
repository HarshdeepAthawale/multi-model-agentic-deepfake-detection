"""SENTINEL: agentic deepfake detection and authenticity verification (Streamlit app)."""
import streamlit as st

import db
import shared

st.set_page_config(page_title="SENTINEL", page_icon="🛡️", layout="wide")
shared.setup()


def login_view():
    st.title("SENTINEL")
    st.caption("Agentic deepfake detection and authenticity verification")
    sign_in, sign_up = st.tabs(["Sign in", "Create account"])

    with sign_in:
        with st.form("signin"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Sign in", type="primary"):
                user = db.authenticate(email, password)
                if user:
                    st.session_state["user"] = user
                    db.audit(user["id"], "login")
                    st.rerun()
                st.error("Wrong email or password, or the account is disabled.")

    with sign_up:
        if db.user_count() == 0:
            st.info("No accounts exist yet. The first account you create becomes the administrator.")
        with st.form("signup"):
            email = st.text_input("Email", key="su_email")
            operative_id = st.text_input("Operative ID (optional)", key="su_op")
            password = st.text_input("Password (8+ characters)", type="password", key="su_pw")
            confirm = st.text_input("Confirm password", type="password", key="su_pw2")
            if st.form_submit_button("Create account", type="primary"):
                if password != confirm:
                    st.error("The passwords do not match.")
                else:
                    user, error = db.create_user(email, password, operative_id)
                    if error:
                        st.error(error)
                    else:
                        st.session_state["user"] = user
                        st.rerun()


user = shared.current_user()
if not user:
    login_view()
    st.stop()

operations = [
    st.Page("views/dashboard.py", title="Dashboard", icon="📊", default=True),
    st.Page("views/scanner.py", title="Scanner", icon="🔍"),
    st.Page("views/history.py", title="Scan history", icon="🗂️"),
    st.Page("views/vault.py", title="Evidence vault", icon="🔒"),
]
system = [st.Page("views/about.py", title="About the model", icon="ℹ️")]
if user["role"] == "admin":
    system.insert(0, st.Page("views/admin.py", title="Admin", icon="🛠️"))

with st.sidebar:
    st.markdown(f"**{user['email']}**")
    st.caption(f"Role: {user['role']}" + (f"  ·  ID: {user['operative_id']}" if user["operative_id"] else ""))
    if st.button("Sign out"):
        db.audit(user["id"], "logout")
        st.session_state.clear()
        st.rerun()

st.navigation({"Operations": operations, "System": system}).run()
