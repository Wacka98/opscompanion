"""Entry point: the Streamlit app plus the session-cookie routes.

    uv run streamlit run server.py

Streamlit's st.App runs app.py exactly as `streamlit run app.py` does and also
serves /oc-auth/session and /oc-auth/clear, which set and remove the HttpOnly
session cookie (see opscompanion/sessions.py). `streamlit run app.py` still
works; you just stay signed in only until the page is reloaded.
"""
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from streamlit.starlette import App  # noqa: E402

from opscompanion import sessions  # noqa: E402

app = App(str(Path(__file__).with_name("app.py")), routes=sessions.routes())
