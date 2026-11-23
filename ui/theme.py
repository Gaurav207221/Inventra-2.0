"""Shared visual system for Inventra 2.0."""

import streamlit as st

CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --inv-navy: #0b2d63;
    --inv-navy-dark: #08234c;
    --inv-blue: #2463c5;
    --inv-blue-2: #3779e8;
    --inv-bg: #edf3fb;
    --inv-border: #d9e4f2;
    --inv-muted: #7890b2;
    --inv-ink: #173b69;
    --inv-sidebar-text: #dce9ff;
    --inv-sidebar-muted: #9bb9e8;
    --inv-sidebar-hover: rgba(255, 255, 255, 0.09);
    --inv-sidebar-active: #f2f6ff;
}

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp {
    background-color: var(--inv-bg);
    background-image: linear-gradient(rgba(49,103,177,.035) 1px, transparent 1px),
                      linear-gradient(90deg, rgba(49,103,177,.035) 1px, transparent 1px);
    background-size: 24px 24px;
    color: var(--inv-ink);
}
[data-testid="stHeader"] { background: rgba(248,251,255,.94); border-bottom: 1px solid var(--inv-border); }
.block-container { padding-top: 1.65rem; padding-bottom: 3rem; max-width: 1600px; }

/* Sidebar: allow Streamlit to manage its outer layout to prevent main-page overlap. */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--inv-navy-dark) 0%, var(--inv-navy) 48%, #103b79 100%) !important;
    border-right: 1px solid rgba(255,255,255,.10);
}
[data-testid="stSidebar"] * { font-family: 'DM Sans', sans-serif; }
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    max-height: 100vh;
    max-height: 100dvh;
    overflow-y: auto;
    overflow-x: hidden;
    scrollbar-width: thin;
    scrollbar-color: rgba(255,255,255,.25) transparent;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { color: var(--inv-sidebar-text); }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #c2d4f0; font-size: .82rem; line-height: 1.55; }

.inv-sidebar-brand { padding: .55rem 0 1.05rem; }
.inv-sidebar-brand-title { color: #fff; font-family: 'Manrope', sans-serif; font-size: 1.30rem; font-weight: 800; letter-spacing: .105em; line-height: 1.4; white-space: nowrap; }
.inv-sidebar-brand-symbol { color: #7eb3ff; margin-right: .15rem; }
.inv-sidebar-brand-subtitle { color: var(--inv-sidebar-muted); font-size: .59rem; font-weight: 600; letter-spacing: .145em; line-height: 1.6; margin-top: .22rem; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #91acd2; font-size: .64rem; font-weight: 700; letter-spacing: .15em; text-transform: uppercase; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #91acd2; font-size: .64rem; font-weight: 700; letter-spacing: .15em; }
[data-testid="stSidebar"] hr { border: none; border-top: 1px solid rgba(255,255,255,.13); margin: .85rem 0; }

[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {
    display: flex; align-items: center; gap: .65rem; min-height: 2.65rem;
    padding: .55rem .70rem; margin: .18rem 0; border: 1px solid transparent;
    border-radius: 7px; color: var(--inv-sidebar-text) !important;
    font-size: .84rem; font-weight: 500; text-decoration: none;
    transition: background-color 150ms ease, border-color 150ms ease;
}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] p { color: inherit !important; font-size: .84rem; font-weight: 500; }
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] svg { color: #a9c5ef; }
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover { background: var(--inv-sidebar-hover); border-color: rgba(255,255,255,.07); }
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"] { background: var(--inv-sidebar-active); border-color: rgba(255,255,255,.30); color: #123b73 !important; font-weight: 700; box-shadow: 0 2px 8px rgba(0,0,0,.08); }
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"] p,
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"] svg { color: #123b73 !important; }

.inv-sidebar-account { padding: .35rem 0 .5rem; overflow-wrap: anywhere; }
.inv-sidebar-account-label { color: #91acd2; font-size: .63rem; font-weight: 700; letter-spacing: .14em; margin-bottom: .45rem; }
.inv-sidebar-account-name { color: #fff; font-size: .81rem; font-weight: 600; line-height: 1.5; overflow-wrap: anywhere; }
.inv-sidebar-account-role { color: #c5daf8; font-size: .72rem; font-weight: 500; margin-top: .2rem; }
[data-testid="stSidebar"] [data-testid="stButton"] button {
    width: 100%; min-height: 2.45rem; padding: .55rem .8rem;
    background: rgba(255,255,255,.045); color: #edf4ff;
    border: 1px solid rgba(255,255,255,.20); border-radius: 7px;
    font-size: .81rem; font-weight: 600; box-shadow: none;
}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover { background: rgba(255,255,255,.13); border-color: rgba(255,255,255,.38); color: #fff; }
.inv-sidebar-footer { color: #91acd2; font-size: .68rem; font-weight: 600; line-height: 1.65; border-top: 1px solid rgba(255,255,255,.13); margin-top: 1rem; padding: .85rem .1rem .25rem; display: flex; flex-direction: column; gap: .2rem; }
.inv-sidebar-footer strong { color: #e0ebff; font-family: 'Manrope', sans-serif; font-weight: 700; letter-spacing: .1em; }
.inv-sidebar-footer span { color: #9bb9e8; font-size: .7rem; }

h1, h2, h3 { font-family: 'Manrope', 'DM Sans', sans-serif; color: #123867; letter-spacing: -.035em; }
h1 { font-size: 2.05rem !important; font-weight: 650 !important; }
h2 { font-size: 1.48rem !important; font-weight: 650 !important; }
h3 { font-size: 1.1rem !important; font-weight: 650 !important; }
/* Main content: readable text contrast */
.stApp,
[data-testid="stAppViewContainer"] {
    color: #173b69;
}

[data-testid="stMain"] p,
[data-testid="stMain"] label,
[data-testid="stMain"] li,
[data-testid="stMain"] span {
    color: #29476b;
}

[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] p {
    color: #526b8b !important;
}

/* Page subtitles and supporting text */
.inv-page-subtitle {
    color: #526b8b;
}

/* Suggested questions and secondary buttons */
button[kind="secondary"] {
    color: #173b69 !important;
    background: #ffffff !important;
    border: 1px solid #9ab0cf !important;
    font-weight: 600 !important;
}

button[kind="secondary"]:hover {
    color: #ffffff !important;
    background: #2463c5 !important;
}

/* AI Copilot chat messages */
[data-testid="stChatMessage"] {
    background: #ffffff;
    border: 1px solid #d9e4f2;
    border-radius: 8px;
    color: #173b69 !important;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] span {
    color: #173b69 !important;
}

/* AI Copilot chat input */
[data-testid="stChatInput"] textarea {
    color: #173b69 !important;
    background: #ffffff !important;
    caret-color: #2463c5;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #647b99 !important;
    opacity: 1;
}

/* Expander text */
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: #29476b !important;
}

/* Metric labels */
[data-testid="stMetricLabel"] {
    color: #526b8b !important;
}
[data-testid="stMetric"] { background: #fff; border: 1px solid var(--inv-border); border-radius: 5px; padding: 1.1rem 1.2rem; box-shadow: 0 4px 14px rgba(25,65,120,.025); }
[data-testid="stMetricLabel"] { color: #7d94b4; font-size: .72rem; letter-spacing: .13em; text-transform: uppercase; }
[data-testid="stMetricValue"] { color: #173e70; font-family: 'Manrope', sans-serif; font-weight: 750; }
[data-testid="stVerticalBlockBorderWrapper"] { background: rgba(255,255,255,.94); border: 1px solid var(--inv-border); border-radius: 5px; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid var(--inv-border); background: #fff; }
.stButton > button, .stFormSubmitButton > button, button[kind="primary"] { border-radius: 5px; background: var(--inv-blue); color: #fff; border: 1px solid var(--inv-blue); font-weight: 600; min-height: 2.55rem; box-shadow: 0 4px 12px rgba(36,99,197,.12); }
.stButton > button:hover, .stFormSubmitButton > button:hover { background: #174f9f; color: #fff; border-color: #174f9f; }
button[kind="secondary"] { border-radius: 5px; border-color: #9ab0cf; color: #234c80; background: #fff; }
[data-baseweb="input"] > div, [data-baseweb="select"] > div, [data-testid="stTextArea"] textarea { border-color: #d3e0f0 !important; border-radius: 5px !important; background: #fff !important; }
[data-testid="stTabs"] button { color: #5c789d; font-weight: 600; }
[data-testid="stTabs"] button[aria-selected="true"] { color: #1f5fb9; border-bottom-color: #2e6fd0; }
hr { border-color: var(--inv-border); }
.inv-eyebrow { color: #2e6bc0; font-size: .68rem; letter-spacing: .22em; font-weight: 700; text-transform: uppercase; margin: 0 0 .35rem 0; }
.inv-page-title { font-family: 'Manrope', sans-serif; font-size: 2rem; letter-spacing: -.045em; color: #153d70; margin: 0; font-weight: 650; }
.inv-page-subtitle { color: #7890b0; margin: .25rem 0 1.4rem 0; font-size: .94rem; }
.inv-panel-title { color: #183f70; font-family: 'Manrope', sans-serif; font-size: 1.15rem; font-weight: 650; }
.inv-status { display: inline-block; padding: .22rem .55rem; font-size: .72rem; background: #fff1d8; color: #a96509; border: 1px solid #f5dfb6; }
[data-testid="stAlert"] { border-radius: 5px; }
@media (max-width: 900px) { .block-container { padding-left: 1rem; padding-right: 1rem; } h1 { font-size: 1.65rem !important; } }
</style>
"""


def apply_theme() -> None:
    """Apply the shared Inventra visual theme."""
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(section: str, title: str, subtitle: str = "") -> None:
    """Render a consistent page heading."""
    st.markdown(
        f"""
        <div class="inv-eyebrow">{section}</div>
        <div class="inv-page-title">{title}</div>
        <div class="inv-page-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True,
    )
