"""Entry point: the Streamlit app plus the session-cookie routes.

    uv run streamlit run server.py

Unlike `streamlit run app.py`, this prints no URL by itself, so it prints one line
saying where to open the app.

Streamlit's st.App runs app.py exactly as `streamlit run app.py` does and also
serves /oc-auth/session and /oc-auth/clear, which set and remove the HttpOnly
session cookie (see opscompanion/auth/sessions.py). `streamlit run app.py` still
works; you just stay signed in only until the page is reloaded.
"""
import contextlib
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from streamlit.starlette import App  # noqa: E402

from opscompanion.auth import sessions  # noqa: E402


@contextlib.asynccontextmanager
async def _announce(_app):
    from streamlit import config

    print(f"OpsCompanion: open http://localhost:{config.get_option('server.port')}", flush=True)
    yield


app = App(str(Path(__file__).with_name("app.py")), routes=sessions.routes(),
          lifespan=_announce)
