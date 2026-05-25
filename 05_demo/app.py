"""Entry-punkt för Streamlit-demon.

Hela appen kör med Streamlits moderna `st.navigation`-API: vi listar
sidorna här och låter Streamlit sköta routingen. Varje sida ansvarar
själv för att rendera sidebaren (via `lib.ui.render_sidebar`).

Kör med:
    streamlit run 05_demo/app.py
"""

import streamlit as st

st.set_page_config(
    page_title="FunctionGemma · lokal aktionsmodell",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page("views/varfor.py", title="Varför", default=True),
    st.Page("views/action_live.py", title="Action live"),
]

st.navigation(pages).run()
