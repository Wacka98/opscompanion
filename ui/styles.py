# ui/styles.py
# Layout only. Colors come from Streamlit's theme, so Light/Dark always blend.
import streamlit as st

def logo(size: int = 22) -> str:
    """Inline warehouse icon. Takes its color from the theme's primary color."""
    return (
        f'<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" '
        'stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" '
        'stroke-linecap="round" xmlns="http://www.w3.org/2000/svg">'
        '<path d="M3 9.5 12 4l9 5.5V20H3z"/>'
        '<path d="M8 20v-6h8v6"/><path d="M8 17h8"/></svg>'
    )

CSS = """
<style>
.block-container { max-width: 820px; padding-top: 2rem; padding-bottom: 6rem; }
header[data-testid="stHeader"] { background: transparent; }
footer, #MainMenu { visibility: hidden; }

h1, h2, h3, .hero-title { font-family: Georgia, "Times New Roman", serif !important;
                          font-weight: 500 !important; letter-spacing: -0.01em; }

.hero { text-align: center; margin: 4rem 0 1.2rem; }
.hero-mark { line-height: 1; margin-bottom: .2rem; color: var(--primary-color, #005386); }
.hero-title { font-size: 2.1rem; margin: .4rem 0 .3rem; }
.hero-sub, .sugg-label, .tip { opacity: .65; }
.hero-sub { font-size: 1rem; }
.sugg-label { font-size: .82rem; margin: 1.2rem 0 .4rem .1rem; }
.tip { font-size: .88rem; padding: .2rem 0 0 .2rem; }

.brand { font-family: Georgia, serif; font-size: 1.4rem; }
.brand svg, .hero-mark svg { vertical-align: -4px; color: var(--primary-color, #005386); }
.pill { display: inline-block; padding: 2px 10px; border-radius: 999px; margin-top: 6px;
        border: 1px solid rgba(128,128,128,.35); opacity: .75; font-size: .76rem; }

[data-testid="stChatMessage"] { background: transparent; padding: .5rem 0; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: rgba(128,128,128,.12); border-radius: 16px; padding: .75rem 1.1rem; }
[data-testid="stChatMessageAvatarUser"] { display: none; }

.stButton > button { border-radius: 12px; text-align: left; }
.stButton > button:disabled { opacity: .45; cursor: not-allowed; }

/* Leftovers from the previous screen (Streamlit marks them data-stale) are hidden if
   still there after half a second, instead of staying faded while a run or sign-in
   finishes. Quick reruns finish sooner, so they don't flicker. */
[data-testid="stElementContainer"][data-stale="true"],
[data-testid="stForm"]:has([data-stale="true"]):not(:has([data-stale="false"])) {
    opacity: 0 !important; transition: opacity .1s linear .5s; }
</style>
"""


def inject_styles():
    st.markdown(CSS, unsafe_allow_html=True)