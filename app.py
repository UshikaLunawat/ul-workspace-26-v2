"""ForgeAI web UI: overview of the runs, a run explorer, chat with any produced agent, and the factory
itself (clarifying questions and a requirements-approval checkpoint).

    streamlit run app.py

Hosted: set GROQ_API_KEY and/or CEREBRAS_API_KEY (and optionally FORGEAI_ACCESS_CODE to lock the
Build page) as environment variables or Streamlit secrets.

Look: "assay office". Each run gets a hallmark (its holdout score, punched into a shield) and every
test is one punch mark: solid = passed, hatched = passed a holdout test, open red cross = failed.
Tokens live in the CSS block below and in .streamlit/config.toml; keep the two in step.
"""

from __future__ import annotations

import html
import json
import os
import re
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

# ---- secrets -> environment (Streamlit Cloud) -------------------------------------------------
try:
    for _k in ("GROQ_API_KEY", "CEREBRAS_API_KEY", "FORGEAI_ACCESS_CODE", "FORGEAI_CHAT_LIMIT"):
        if _k in st.secrets and not os.environ.get(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:  # no secrets file locally
    pass

from forgeai.config import ROOT, load_config  # noqa: E402
from forgeai.llm import LLM, LLMError, detect_backend  # noqa: E402

RUNS = ROOT / "runs"
UPLOADS = ROOT / "scratch" / "uploads"
REPO = "https://github.com/UshikaLunawat/ul-workspace-26-v2"
CHAT_LIMIT = int(os.environ.get("FORGEAI_CHAT_LIMIT", "30"))
CAT_LABEL = {"retrieval_miss": "Retrieval miss", "prompt_defect": "Prompt defect", "hallucination": "Hallucination", "wrong_refusal": "Wrong refusal"}
TYPE_LABEL = {"single": "Single document", "cross": "Two documents", "ambiguous": "Ambiguous phrasing", "refusal": "Must refuse",
              "off_topic": "Off topic", "not_in_docs": "Not in documents", "tool": "Needs a tool"}
RUN_KIND = {"hr": ("Demo 1", "demo"), "spares": ("Demo 2", "demo"), "rehearsal": ("Unseen-brief rehearsal", "unseen")}
PROTECTED = set(RUN_KIND)

# palette (mirrors the CSS variables; Altair and the SVG hallmark need literal values)
INK, INK2, RULE, GOLD, FAIL, PLATE = "#111518", "#47525a", "#c9d1d7", "#f2b705", "#b3261e", "#f7f9fa"

st.set_page_config(page_title="ForgeAI", page_icon=":material/verified:", layout="wide")

st.html(
    """<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,400..800&display=swap');
:root { --steel:#e9edf0; --plate:#f7f9fa; --ink:#111518; --ink2:#47525a; --rule:#c9d1d7;
        --gold:#f2b705; --fail:#b3261e; --ff:"Archivo", system-ui, -apple-system, "Segoe UI", sans-serif; }
header[data-testid="stHeader"] { display: none; }
.stApp { background: var(--steel); }
.stApp, .stApp p, .stApp li, .stApp td { font-variant-numeric: tabular-nums; }
.block-container { max-width: 1280px; padding: 0 40px 80px; }
@media (max-width: 640px) { .block-container { padding: 0 20px 64px; } }
.stApp :focus-visible { outline: 3px solid var(--ink) !important; outline-offset: 2px; }

/* ---- top bar ---- */
.st-key-f-nav { align-items: center; gap: 4px !important; border-bottom: 1px solid var(--rule); padding: 14px 0; flex-wrap: wrap; }
.st-key-f-nav > div { width: auto !important; flex: 0 0 auto; }
.st-key-f-nav [data-testid="stPageLink-NavLink"] > span:has([data-testid="stIconMaterial"]) { display: none; }
.st-key-f-nav [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
.st-key-f-nav [data-testid="stMarkdownContainer"] p.f-brand { margin: 0 24px 0 0 !important; }
.f-brand { font: 800 20px/1.25 var(--ff); font-stretch: 125%; letter-spacing: -.01em; color: var(--ink); margin: 0 24px 0 0; white-space: nowrap; }
.st-key-f-nav [data-testid="stPageLink-NavLink"] { padding: 8px 12px; border-radius: 2px; background: none !important; min-height: 40px; }
.st-key-f-nav [data-testid="stPageLink-NavLink"] p { font: 500 15px/1.2 var(--ff); color: var(--ink2); }
.st-key-f-nav [data-testid="stPageLink-NavLink"]:hover p { color: var(--ink); }
@media (max-width: 640px) {
  .st-key-f-nav { padding: 12px 0 0; gap: 0 !important; }
  .st-key-f-nav > div:first-child { flex: 0 0 100% !important; width: 100% !important; padding: 2px 0 4px; }
  .st-key-f-nav [data-testid="stPageLink-NavLink"] { padding-left: 0; padding-right: 0; margin-right: 22px; }
  .st-key-f-nav [data-testid="stPageLink-NavLink"] { padding: 8px 10px; }
}

/* ---- run switcher: a row of mini hallmarks ---- */
[class*="st-key-f-sw"] { gap: 0 24px !important; border-bottom: 1px solid var(--rule); overflow-x: auto; flex-wrap: nowrap !important; scrollbar-width: none; }
[class*="st-key-f-sw"] > div { width: auto !important; flex: 0 0 auto; }
[class*="st-key-f-sw"] button { background: none !important; border: 1px solid transparent !important; box-shadow: none !important; padding: 12px 0 !important;
  min-height: 48px; color: var(--ink2) !important; gap: 0; }
[class*="st-key-f-sw"] button p { font: 500 15px/1.2 var(--ff); white-space: nowrap; }
[class*="st-key-f-sw"] button:hover { color: var(--ink) !important; }
[class*="st-key-f-sw"] button::before { display: inline-grid; place-items: center; width: 34px; height: 24px; margin-right: 10px; flex: none;
  border: 1.5px solid currentColor; border-radius: 3px 3px 12px 12px; font: 700 12px/1 var(--ff); color: inherit; }

/* ---- buttons, tabs, inputs ---- */
.stApp button[data-testid^="stBaseButton"] { border-radius: 2px; font-family: var(--ff); }
.stApp button[data-testid^="stBaseButton"] p { font-weight: 600; }
[data-testid="stBaseButton-primary"] { background: var(--ink) !important; border: 1.5px solid var(--ink) !important; color: #fff !important; }
[data-testid="stBaseButton-primary"]:hover { background: #2b343a !important; border-color: #2b343a !important; }
[data-testid="stBaseButton-secondary"] { background: transparent; border: 1.5px solid var(--ink); color: var(--ink); }
[data-testid="stBaseButton-secondary"]:hover { background: var(--plate); border-color: var(--ink); color: var(--ink); }
[data-testid="stBaseButton-secondary"]:disabled { border-color: var(--rule); color: var(--ink2); background: transparent; }
button[kind] p { overflow-wrap: anywhere; }
.stTabs [data-baseweb="tab-list"] { gap: 24px; overflow-x: auto; scrollbar-width: none; }
.stTabs [data-baseweb="tab"] { padding: 12px 0; background: none; }
.stTabs [data-baseweb="tab"] p { font: 500 15px/1.2 var(--ff); color: var(--ink2); white-space: nowrap; }
.stTabs [aria-selected="true"] p { color: var(--ink); font-weight: 650; }
.stTabs [data-baseweb="tab-highlight"] { background: var(--gold); height: 3px; }
.stTabs [data-baseweb="tab-border"] { background: var(--rule); }
[data-testid="stAlertContainer"] { border-radius: 2px; }
[data-testid="stExpander"] details { border-radius: 2px; border-color: var(--rule); background: var(--plate); }
[data-testid="stWidgetLabel"] p { font-size: 15px; }
[data-testid="stCaptionContainer"], .stCaption { font-size: 13px; color: var(--ink2); }
/* markdown tables (scorecards, reports) scroll sideways instead of squashing on phones */
[data-testid="stMarkdownContainer"] table { display: block; overflow-x: auto; max-width: 100%; font-size: 15px; }
[data-testid="stMarkdownContainer"] th, [data-testid="stMarkdownContainer"] td { white-space: nowrap; }
[data-testid="stMarkdownContainer"] td:last-child { white-space: normal; min-width: 14rem; }
[data-testid="stMarkdownContainer"] h4 { font: 700 19px/1.3 var(--ff); margin-top: 24px; }
[data-testid="stMarkdownContainer"] h5 { font: 700 16px/1.3 var(--ff); }

/* ---- chat ---- */
[data-testid="stChatMessage"] { padding: 12px 14px; border-radius: 2px; background: transparent; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) { background: var(--plate); border: 1px solid var(--rule); }
[data-testid="stChatMessageAvatarUser"] { background: var(--ink) !important; color: #fff !important; border-radius: 2px; }
[data-testid="stChatMessageAvatarAssistant"] { background: var(--gold) !important; color: var(--ink) !important; border-radius: 2px 2px 12px 12px; }
[data-testid="stChatInput"] { border-radius: 2px; }
.st-key-f-ex { display: grid !important; grid-template-columns: 1fr 1fr; gap: 8px !important; }
.st-key-f-ex > div { width: auto !important; }
@media (max-width: 640px) { .st-key-f-ex { grid-template-columns: 1fr; } }
.st-key-f-ex button { justify-content: flex-start; text-align: left; padding: 10px 14px; min-height: 56px; background: var(--plate); border-color: var(--rule); }
.st-key-f-ex button p { font-size: 15px; line-height: 1.4; font-weight: 500 !important; }

/* ---- type ---- */
[data-testid="stMarkdownContainer"] .f-kind { font: 400 15px/1.4 var(--ff); color: var(--ink2); margin: 0 0 6px; }
[data-testid="stMarkdownContainer"] h1.f-h1 { font: 800 44px/1.04 var(--ff) !important; font-stretch: 125% !important; letter-spacing: -.02em; color: var(--ink); margin: 0; padding: 0; }
[data-testid="stMarkdownContainer"] h1.f-h1.s { font-size: 28px !important; line-height: 1.15 !important; max-width: 32ch; }
[data-testid="stMarkdownContainer"] h2.f-h2 { font: 800 22px/1.2 var(--ff) !important; font-stretch: 125% !important; letter-spacing: -.01em; color: var(--ink); margin: 64px 0 20px !important; padding: 0 !important; }
[data-testid="stMarkdownContainer"] h2.f-label { font: 700 15px/1.3 var(--ff) !important; font-stretch: 112% !important; color: var(--ink); margin: 40px 0 14px !important; padding: 0 !important; }
[data-testid="stMarkdownContainer"] h2.f-label.top { margin-top: 32px !important; }
[data-testid="stMarkdownContainer"] .f-lede { font: 400 19px/1.5 var(--ff); color: var(--ink2); max-width: 60ch; margin: 12px 0 0; }
[data-testid="stMarkdownContainer"] .f-note { color: var(--ink2); font-size: 15px; margin: 0 0 12px; max-width: 66ch; }
[data-testid="stMarkdownContainer"] .f-verdict { font: 500 22px/1.35 var(--ff); color: var(--ink); max-width: 34ch; margin: 14px 0 0; }
.f-verdict b { font-weight: 800; }
@media (max-width: 640px) {
  [data-testid="stMarkdownContainer"] h1.f-h1 { font-size: 28px !important; }
  [data-testid="stMarkdownContainer"] h1.f-h1.s { font-size: 22px !important; }
  [data-testid="stMarkdownContainer"] .f-verdict { font-size: 19px; }
  [data-testid="stMarkdownContainer"] .f-lede { font-size: 16px; }
  [data-testid="stMarkdownContainer"] h2.f-h2 { margin-top: 40px; }
}

/* ---- the hallmark and the strike ---- */
.f-head { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 32px; align-items: center; margin: 32px 0 8px; }
.hall { display: block; width: 168px; height: auto; overflow: visible; }
.hall .hn { font: 800 64px var(--ff); font-stretch: 125%; fill: var(--ink); letter-spacing: -1px; }
.hall .hn.w { font-size: 50px; }
.hall .hs.w { font-size: 12.5px; }
.hall .hs { font: 700 15px var(--ff); fill: var(--ink); letter-spacing: .04em; }
.hall.strike { animation: press .55s cubic-bezier(.2, .9, .25, 1.2) both; transform-origin: 50% 45%; }
@keyframes press { 0% { transform: scale(1.22); filter: blur(1px); opacity: .4; } 60% { transform: scale(.97); filter: none; } 100% { transform: none; opacity: 1; } }
@media (max-width: 640px) { .f-head { grid-template-columns: 96px minmax(0, 1fr); gap: 18px; margin-top: 24px; } .f-head .hall { width: 96px; } }
.f-brief { margin: 24px 0 0; max-width: 66ch; color: var(--ink2); font-size: 16px; line-height: 1.55; }
.f-brief summary { cursor: pointer; color: var(--ink); font-weight: 600; padding: 4px 0; width: max-content; }
.f-brief p { margin: 8px 0 0; }

.f-strip { display: flex; flex-wrap: wrap; gap: 24px 32px; }
.f-strip .grp > span { display: block; font-size: 13px; color: var(--ink2); margin-bottom: 8px; }
.f-strip .grp > div { display: flex; flex-wrap: wrap; gap: 6px; }
.pm { display: inline-block; width: 22px; height: 26px; border-radius: 2px 2px 11px 11px; background: var(--ink);
      animation: punch .3s ease-out both; animation-delay: calc(var(--i) * 35ms + .45s); position: relative; }
.pm.h { background: repeating-linear-gradient(135deg, var(--ink) 0 2px, #3d474e 2px 4px); }
.pm.x { background: transparent; border: 2px solid var(--fail); }
.pm.x::after { content: ""; position: absolute; inset: 4px 3px;
  background: linear-gradient(45deg, transparent 44%, var(--fail) 44% 56%, transparent 56%), linear-gradient(-45deg, transparent 44%, var(--fail) 44% 56%, transparent 56%); }
@keyframes punch { from { transform: scale(1.5); opacity: 0; } to { transform: none; opacity: 1; } }
[data-testid="stMarkdownContainer"] .f-key { display: flex; flex-wrap: wrap; gap: 8px 20px; margin: 24px 0 0; font-size: 13px; color: var(--ink2); }
.f-key em { display: inline-block; width: 12px; height: 14px; border-radius: 1px 1px 6px 6px; vertical-align: -2px; margin-right: 6px; background: var(--ink); }
.f-key em.h { background: repeating-linear-gradient(135deg, var(--ink) 0 2px, #3d474e 2px 4px); }
.f-key em.x { background: none; border: 2px solid var(--fail); }
.f-mini { display: flex; flex-wrap: wrap; gap: 3px; margin: 20px 0 0; }
@media (max-width: 1100px) and (min-width: 641px) {
  [class*="st-key-f-ovcols"] [data-testid="stHorizontalBlock"] { flex-wrap: wrap; row-gap: 40px; }
  [class*="st-key-f-ovcols"] [data-testid="stColumn"] { flex: 1 1 100% !important; width: 100% !important; min-width: 100% !important; }
  [class*="st-key-f-ovcols"] [data-testid="stColumn"] > div { max-width: 620px; }
}
@media (max-width: 640px) { .f-mini { gap: 2px; } .ov-run { grid-template-columns: 84px minmax(0, 1fr); } .ov-run .hall { width: 84px; } }
.f-mini .pm { width: 9px; height: 11px; border-radius: 1px 1px 5px 5px; animation-delay: calc(var(--i) * 18ms + .25s); }
.f-mini .pm.x { border-width: 1.5px; }
.f-mini .pm.x::after { display: none; }
@media (prefers-reduced-motion: reduce) { .hall, .pm { animation: none !important; } }

/* ---- aside: failures, the optimizer, what it declines ---- */
.st-key-f-aside { border-left: 1px solid var(--rule); padding-left: 40px; }
@media (max-width: 640px) { .st-key-f-aside { border-left: 0; border-top: 1px solid var(--rule); padding: 24px 0 0; } }
.f-fail { list-style: none; padding: 0; margin: 0; display: grid; gap: 14px; }
.f-fail li { display: grid; grid-template-columns: 44px minmax(0, 1fr); gap: 2px 12px; margin: 0; }
.f-fail code { font: 700 14px/1.45 var(--ff); color: var(--fail); background: none; padding: 0; }
.f-fail p { font-size: 15px; line-height: 1.4; margin: 0; }
.f-fail small { grid-column: 2; font-size: 13px; color: var(--ink2); line-height: 1.4; }
[data-testid="stMarkdownContainer"] .f-more { font-size: 13px; color: var(--ink2); margin: 12px 0 4px; }
.f-chg { font-size: 15px; line-height: 1.45; margin: 0; }
.f-chg strong { display: block; font: 800 28px/1.15 var(--ff); font-stretch: 125%; letter-spacing: -.01em; margin-bottom: 6px; }
.f-chg small { display: block; font-size: 13px; color: var(--ink2); margin-top: 6px; }
.f-dl { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 6px 14px; font-size: 15px; margin: 0; }
.f-dl dt { color: var(--ink2); margin: 0; }
.f-dl dd { margin: 0; }

/* ---- overview ---- */
.ov-run { display: grid; grid-template-columns: 104px minmax(0, 1fr); gap: 18px; align-items: center; }
.ov-run .hall { width: 104px; }
[data-testid="stMarkdownContainer"] .ov-run h3 { font: 800 19px/1.15 var(--ff) !important; font-stretch: 125% !important; letter-spacing: -.01em; margin: 0; padding: 0; color: var(--ink); }
.ov-run .f-kind { font-size: 13px !important; margin-bottom: 4px !important; }
.ov-run p.v { font-size: 15px; line-height: 1.4; margin: 6px 0 0; }
[class*="st-key-f-ovb"] { flex-wrap: wrap; gap: 8px !important; margin-top: 4px; }
[class*="st-key-f-ovb"] > div { width: auto !important; flex: 1 1 130px; }
[class*="st-key-f-ovb"] button { width: 100%; white-space: nowrap; }
.f-how { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 24px 32px; margin: 0; }
.f-how div { border-top: 1px solid var(--ink); padding-top: 12px; }
.f-how dt { font-weight: 700; font-size: 16px; margin: 0 0 4px; }
.f-how dd { margin: 0; font-size: 15px; color: var(--ink2); line-height: 1.5; }
.f-trust { list-style: none; padding: 0; margin: 0; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 20px 48px; }
.f-trust li { margin: 0; font-size: 15px; line-height: 1.5; color: var(--ink2); max-width: 60ch; }
.f-trust b { display: block; color: var(--ink); font-size: 16px; margin-bottom: 2px; }
@media (max-width: 900px) { .f-how { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 640px) { .f-how, .f-trust { grid-template-columns: 1fr; } }

/* ---- one test: the examiner's sheet ---- */
.f-lab { font-size: 13px; color: var(--ink2); margin: 20px 0 6px; }
.f-lab:first-child { margin-top: 0; }
[data-testid="stMarkdownContainer"] .f-q { font: 500 19px/1.4 var(--ff); max-width: 62ch; margin: 0; }
.f-ans { border-left: 2px solid var(--rule); padding-left: 16px; max-width: 66ch; font-size: 16px; line-height: 1.55; }
.f-ans p { margin: 0 0 10px; }
.f-ans mark, .f-claims li { background: none; color: inherit; text-decoration: underline wavy var(--fail); text-decoration-thickness: 1.5px; text-underline-offset: 4px; }
.f-claims { margin: 8px 0 0; padding-left: 18px; font-size: 15px; }
.f-sheet { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); border-top: 1px solid var(--rule); border-left: 1px solid var(--rule); }
.f-sheet div { border-right: 1px solid var(--rule); border-bottom: 1px solid var(--rule); padding: 10px 12px; display: flex; justify-content: space-between; gap: 12px; font-size: 15px; background: var(--plate); }
.f-sheet div span:first-child { color: var(--ink2); }
.f-sheet .bad { color: var(--fail); font-weight: 700; }
@media (max-width: 640px) { .f-sheet { grid-template-columns: 1fr; } }
.f-why { margin: 16px 0 0; border: 2px solid var(--ink); padding: 12px 14px; font-size: 16px; line-height: 1.5; max-width: 66ch; }
.f-why.bad { border-color: var(--fail); }

/* charts: Streamlit's hover toolbar and vega's action menu sit under other content when tabbed to */
[data-testid="stElementToolbar"], .vega-embed details { display: none !important; }
[data-testid="stBottomBlockContainer"] { max-width: 1280px; padding: 12px 40px 24px; }
@media (max-width: 640px) { [data-testid="stBottomBlockContainer"] { padding: 8px 20px 16px; } }

/* ---- small parts ---- */
.f-off { border-left: 3px solid var(--gold); background: var(--plate); padding: 12px 16px; max-width: 66ch; font-size: 15px; line-height: 1.5; margin: 0; }
.f-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 16px 32px; margin: 16px 0 24px; }
.f-stat { border-top: 1px solid var(--rule); padding-top: 10px; min-width: 0; }
.f-stat .v { font: 800 28px/1.1 var(--ff); font-stretch: 125%; color: var(--ink); }
.f-stat .k { font-size: 13px; color: var(--ink2); margin-top: 4px; line-height: 1.3; }
.f-row { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin: 8px 0; font-size: 15px; }
.chip { display: inline-block; padding: 2px 8px; border-radius: 2px; font: 500 13px/1.45 var(--ff);
        border: 1px solid var(--rule); background: var(--plate); color: var(--ink); overflow-wrap: anywhere; }
.chip.warn { border-color: #c99400; background: #fdf1c9; }
.chip.none { color: var(--ink2); font-style: italic; }
.f-foot { margin-top: 56px; padding-top: 16px; border-top: 1px solid var(--rule); color: var(--ink2); font-size: 13px; line-height: 1.6; }
.f-foot code { font: 600 13px var(--ff); color: var(--ink); background: none; padding: 0; }
.f-foot a { color: var(--ink); }
</style>"""
)


# ---- helpers -------------------------------------------------------------------------------
@st.cache_resource
def get_llm() -> LLM:
    return LLM(load_config())


def backend_ok() -> bool:
    return detect_backend()[0] != "none"


def load_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def esc(x) -> str:
    return html.escape(str(x))


def humanize(name: str) -> str:
    """'MeridianHRAssistant' -> 'Meridian HR Assistant'."""
    name = re.sub(r"[_-]+", " ", name or "").strip()
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name)


def clip(text: str, n: int) -> str:
    text = " ".join((text or "").split())
    if len(text) <= n:
        return text
    cut = text[:n].rsplit(" ", 1)[0].rstrip(",;:-")
    return cut + "…"


def pct(x) -> str:
    return "–" if x is None else f"{x:.0%}"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def chips(items: list[str], kind: str, empty: str = "none") -> str:
    return "".join(f'<span class="chip {kind}">{esc(i)}</span>' for i in items) or f'<span class="chip none">{esc(empty)}</span>'


def md_file(p: Path) -> str:
    """A run's markdown inside a tab: drop the file's own H1 and shrink headings."""
    return md_file_text(p.read_text(encoding="utf-8")) if p.exists() else ""


def md_file_text(text: str) -> str:
    lines = text.splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    return "\n".join(re.sub(r"^(#{1,3}) ", lambda m: "#" * (len(m.group(1)) + 2) + " ", ln) for ln in lines)


def completed_runs() -> list[Path]:
    if not RUNS.exists():
        return []
    runs = [p for p in RUNS.iterdir() if p.is_dir() and (p / "report.md").exists() and (p / "agent_definition.json").exists()]
    order = {"hr": 0, "spares": 1, "rehearsal": 2}
    return sorted(runs, key=lambda p: (order.get(p.name, 9), -p.stat().st_mtime))


def run_kind(run: Path) -> tuple[str, str]:
    return RUN_KIND.get(run.name, ("Built here", "built"))


def run_summary(run: Path) -> dict:
    hist = load_json(run / "scorecards.json") or []
    final = load_json(run / "final_results.json") or {}
    defn = load_json(run / "agent_definition.json") or {}
    evalset = load_json(run / "evalset.json") or {}
    brief_p = run / "brief.txt"
    log = run / "changelog.md"
    stop = re.search(r"\*\*Loop ended:\*\*\s*(.+)", log.read_text(encoding="utf-8")) if log.exists() else None
    inv = load_json(run / "inventory.json") or {}

    # one row per test, in test-set order, for the punch marks and the failure list
    cases = {c.get("id"): c for c in evalset.get("cases", [])}
    rows = []
    for x in final.get("results", []):
        v = x.get("verdict", {}) or {}
        c = cases.get(x.get("case_id"), {})
        rows.append({"id": x.get("case_id"), "type": v.get("type") or c.get("type"), "split": v.get("split") or c.get("split", "dev"),
                     "passed": bool(v.get("passed")), "question": x.get("question") or c.get("question", ""), "v": v})
    hold = [x for x in rows if x["split"] == "holdout"]
    return {
        "name": humanize(defn.get("name") or run.name), "run": run, "s": final.get("scorecard", {}) or {},
        "base": (hist[0].get("scorecard", {}) if hist else {}), "hist": hist, "defn": defn,
        "req": load_json(run / "requirements.json") or {}, "evalset": evalset,
        "final": final, "ledger": load_json(run / "ledger.json") or {},
        "kept": sum(1 for h in hist[1:] if h.get("accepted")), "iterations": max(0, len(hist) - 1),
        "brief": brief_p.read_text(encoding="utf-8").strip() if brief_p.exists() else defn.get("brief", ""),
        "stop": stop.group(1).strip() if stop else "",
        "docs": [d.get("doc_id") for d in inv.get("documents", []) if d.get("doc_id")],
        "rows": rows, "n": len(rows), "n_pass": sum(x["passed"] for x in rows),
        "h_n": len(hold), "h_pass": sum(x["passed"] for x in hold),
    }


def run_label(run: Path) -> str:
    defn = load_json(run / "agent_definition.json") or {}
    return f"{humanize(defn.get('name') or run.name)}  ·  {run_kind(run)[0]}"


def stat(value, label) -> str:
    return f'<div class="f-stat"><div class="v">{esc(value)}</div><div class="k">{esc(label)}</div></div>'


def iter_label(h: dict) -> str:
    i = h.get("iteration", 0)
    if i == 0:
        return "Baseline"
    return f"Iter {i}" + ("" if h.get("accepted") else " (reverted)")


def page_head(kind: str, title: str, lede: str = ""):
    st.markdown(
        f'<div style="margin-top:32px"><p class="f-kind">{esc(kind)}</p><h1 class="f-h1">{esc(title)}</h1>'
        + (f'<p class="f-lede">{esc(lede)}</p>' if lede else "") + "</div>",
        unsafe_allow_html=True,
    )


# ---- the hallmark and the punch marks --------------------------------------------------------
def hall_number(r: dict) -> int | None:
    if r["h_n"]:
        return round(100 * r["h_pass"] / r["h_n"])
    rate = r["s"].get("holdout_pass_rate", r["s"].get("pass_rate"))
    return None if rate is None else round(100 * rate)


def hallmark(r: dict, strike: bool = False) -> str:
    """The run's holdout score punched into a shield. Drawn from the run's own results."""
    num = hall_number(r)
    num_txt = "–" if num is None else str(num)
    sub = f"HOLDOUT {r['h_pass']}/{r['h_n']}" if r["h_n"] else "NO HOLDOUT"
    aria = f"Hallmark: {num_txt} percent on holdout tests, {r['h_pass']} of {r['h_n']}" if r["h_n"] else f"Hallmark: {num_txt} percent"
    return (
        f'<svg class="hall{" strike" if strike else ""}" viewBox="0 0 168 196" role="img" aria-label="{esc(aria)}">'
        f'<path d="M8 8h152v112c0 38-34 66-76 68C42 186 8 158 8 120z" fill="{GOLD}" stroke="{INK}" stroke-width="5"/>'
        f'<path d="M20 20h128v98c0 31-28 54-64 56-36-2-64-25-64-56z" fill="none" stroke="{INK}" stroke-width="1.5"/>'
        f'<text x="84" y="{102 if len(num_txt) < 3 else 98}" text-anchor="middle" class="hn{" w" if len(num_txt) > 2 else ""}">{num_txt}</text>'
        f'<text x="84" y="138" text-anchor="middle" class="hs{" w" if len(sub) > 11 else ""}">{sub}</text></svg>'
    )


def _mark(x: dict, i: int) -> str:
    cls = "pm" + (" h" if x["split"] == "holdout" else "") + ("" if x["passed"] else " x")
    return f'<b class="{cls}" style="--i:{i}" title="{esc(x["id"])} · {esc(clip(x["question"], 90))}"></b>'


def punch_strip(r: dict) -> str:
    """One mark per test, grouped by test type, in the order the factory wrote them."""
    order = list(TYPE_LABEL) + sorted({x["type"] for x in r["rows"]} - set(TYPE_LABEL), key=str)
    i, groups = 0, []
    for t in order:
        g = [x for x in r["rows"] if x["type"] == t]
        if not g:
            continue
        label = TYPE_LABEL.get(t, humanize(str(t)))
        ok = sum(x["passed"] for x in g)
        marks = "".join(_mark(x, i + k) for k, x in enumerate(g))
        i += len(g)
        groups.append(f'<div class="grp" role="img" aria-label="{esc(label)}: {ok} of {len(g)} passed"><span>{esc(label)} · {len(g)}</span><div>{marks}</div></div>')
    key = '<p class="f-key"><span><em></em>passed</span><span><em class="h"></em>passed, holdout test</span><span><em class="x"></em>failed</span></p>'
    return f'<div class="f-strip">{"".join(groups)}</div>{key}'


def mini_strip(r: dict) -> str:
    marks = "".join(_mark(x, i) for i, x in enumerate(r["rows"]))
    return f'<div class="f-mini" role="img" aria-label="{r["n_pass"]} of {r["n"]} tests passed">{marks}</div>'


def verdict(r: dict) -> str:
    if not r["n"]:
        return "No graded tests in this run."
    out = f'Passes <b>{r["n_pass"]} of {r["n"]}</b> tests'
    if r["h_n"]:
        out += ", and " + (f'<b>all {r["h_n"]}</b>' if r["h_pass"] == r["h_n"] else f'<b>{r["h_pass"]} of the {r["h_n"]}</b>') + " it never trained against"
    return out + "."


def fault_text(v: dict) -> str:
    """The judge's verdict on a failed test, in a sentence a reviewer reads once."""
    sub, reason = v.get("subtype") or "", v.get("reason") or ""
    n_claims = len(v.get("unsupported_claims") or [])
    missing = "missing key facts" in reason
    if sub == "unsupported_claims":
        s = f"Said {'one thing' if n_claims == 1 else f'{n_claims} things'} no excerpt supports"
        return s + (", and left out key facts" if missing else "")
    if sub == "under_refusal":
        return "Answered when it should have said the documents don't cover it"
    if sub == "over_refusal":
        return "Declined a question the documents do answer"
    if sub == "incomplete_answer":
        m = re.search(r"\((\d+)% recall\)", reason)
        return "Left out key facts" + (f" ({m.group(1)}% of them found)" if m else "")
    if sub == "expected_tool_not_called":
        return f"Didn't call the {v.get('expected_tool') or 'expected'} tool, and left out key facts"
    if sub == "answered_out_of_scope_with_invented_content":
        return "Made up an answer to a question the documents don't cover"
    return reason or CAT_LABEL.get(v.get("category"), "Failed")


def run_switcher(runs: list[Path], state_key: str, prefix: str) -> Path:
    """A row of mini hallmarks; picking one sets st.session_state[state_key]."""
    names = [p.name for p in runs]
    if st.session_state.get(state_key) not in names:
        st.session_state[state_key] = names[0]
    css = []
    with st.container(key=f"f-sw-{prefix}", horizontal=True):
        for p in runs:
            r = run_summary(p)
            num = hall_number(r)
            key = f"{prefix}_{p.name}"
            css.append(f'.st-key-{key} button::before{{content:"{"–" if num is None else num}"}}')
            if p.name == st.session_state[state_key]:
                css.append(f".st-key-{key} button{{color:{INK}!important}} .st-key-{key} button p{{font-weight:650}}"
                           f" .st-key-{key} button::before{{background:{GOLD};border-color:{INK}}}")
            label = r["name"] + (" · unseen brief" if run_kind(p)[1] == "unseen" else "")
            st.button(label, key=key, on_click=st.session_state.__setitem__, args=(state_key, p.name))
    st.html("<style>" + "\n".join(css) + "</style>")
    return runs[names.index(st.session_state[state_key])]


# ---- charts --------------------------------------------------------------------------------
def _chart(c):
    c = (c.properties(padding={"left": 10, "right": 10, "top": 6, "bottom": 2})
         .configure(font="Archivo")
         .configure_view(strokeWidth=0)
         .configure_axis(grid=False, labelFontSize=13, titleFontSize=13, labelColor=INK2, domainColor=RULE, tickColor=RULE, labelFont="Archivo")
         .configure_legend(labelFontSize=13, labelColor=INK2, labelFont="Archivo", symbolSize=90, symbolType="square", padding=0, offset=10, rowPadding=4, columnPadding=14))
    st.altair_chart(c, width="stretch")


def chart_pass_rates(hist: list[dict]):
    rows = []
    for h in hist:
        sc = h.get("scorecard", {})
        for key, lab in (("pass_rate", "Overall"), ("dev_pass_rate", "Dev"), ("holdout_pass_rate", "Holdout")):
            if sc.get(key) is not None:
                rows.append({"Iteration": iter_label(h), "Split": lab, "Pass rate": sc[key]})
    if not rows:
        return
    order = [iter_label(h) for h in hist]
    c = alt.Chart(pd.DataFrame(rows)).mark_bar(stroke=INK, strokeWidth=1).encode(
        x=alt.X("Iteration:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, labelLimit=110)),
        xOffset=alt.XOffset("Split:N", sort=["Overall", "Dev", "Holdout"]),
        y=alt.Y("Pass rate:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", tickCount=5, grid=True, gridColor="#d7dde1"), title=None),
        color=alt.Color("Split:N", sort=["Overall", "Dev", "Holdout"], scale=alt.Scale(range=[INK, "#9aa5ad", GOLD]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Iteration", "Split", alt.Tooltip("Pass rate:Q", format=".0%")],
    ).properties(height=250)
    _chart(c)


def chart_failures(hist: list[dict]):
    rows = [{"Iteration": iter_label(h), "Category": CAT_LABEL.get(k, k), "Cases": v}
            for h in hist for k, v in (h.get("scorecard", {}).get("failure_categories") or {}).items() if v]
    if not rows:
        st.caption("No failures recorded.")
        return
    order = [iter_label(h) for h in hist]
    c = alt.Chart(pd.DataFrame(rows)).mark_bar(stroke=PLATE, strokeWidth=1).encode(
        x=alt.X("Iteration:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, labelLimit=110)),
        y=alt.Y("sum(Cases):Q", title=None, axis=alt.Axis(tickMinStep=1, grid=True, gridColor="#d7dde1")),
        color=alt.Color("Category:N", scale=alt.Scale(domain=list(CAT_LABEL.values()), range=["#9aa5ad", INK2, FAIL, GOLD]), legend=alt.Legend(orient="bottom", title=None, columns=2)),
        tooltip=["Iteration", "Category", "Cases"],
    ).properties(height=250)
    _chart(c)


def chart_hbar(data: dict[str, float], height_per: int = 30):
    if not data:
        return
    df = pd.DataFrame({"Label": list(data), "Pass rate": list(data.values())})
    c = alt.Chart(df).mark_bar(color=INK).encode(
        y=alt.Y("Label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=160, labelPadding=6)),
        x=alt.X("Pass rate:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", tickCount=5, grid=True, gridColor="#d7dde1"), title=None),
        tooltip=["Label", alt.Tooltip("Pass rate:Q", format=".0%")],
    ).properties(height=max(90, height_per * len(df)))
    _chart(c)


# ---- pages ---------------------------------------------------------------------------------
def page_overview():
    st.markdown(
        '<div style="margin-top:40px"><h1 class="f-h1 s">ForgeAI turns a one-paragraph brief and a folder of documents into a tested agent.</h1>'
        '<p class="f-lede">Here are three it built. The number on each hallmark is the share of held-out tests it passed:'
        " tests the optimizer never saw, so they're the honest score.</p></div>",
        unsafe_allow_html=True,
    )
    runs = completed_runs()
    if not runs:
        st.info("No completed runs yet. Build one on the Build page.")
    st.write("")
    for row_start in range(0, len(runs), 3):
        cols = st.container(key=f"f-ovcols-{row_start}").columns(3, gap="large")
        for col, run in zip(cols, runs[row_start:row_start + 3]):
            r = run_summary(run)
            kind = run_kind(run)[0]
            tools = [t.get("name", "?") for t in r["defn"].get("tools", [])]
            facts = f'{plural(len(r["docs"]), "document")} · ' + (", ".join(tools) if tools else "no tools")
            with col:
                st.markdown(
                    f'<div class="ov-run">{hallmark(r)}<div><p class="f-kind">{esc(kind)}</p><h3>{esc(r["name"])}</h3>'
                    f'<p class="v">{verdict(r)}</p></div></div>{mini_strip(r)}<p class="f-more">{esc(facts)}</p>',
                    unsafe_allow_html=True,
                )
                row = st.container(key=f"f-ovb-{run.name}", horizontal=True)
                if row.button("Open the run", key=f"exp_{run.name}"):
                    st.session_state.explore_run = run.name
                    st.switch_page(PAGES["explore"])
                if row.button("Chat with it", key=f"chat_{run.name}"):
                    st.session_state.chat_run = run.name
                    st.switch_page(PAGES["chat"])

    st.markdown(
        """<h2 class="f-h2">How a run works</h2>
<dl class="f-how">
  <div><dt>Interview</dt><dd>Reads every document, asks at most five questions, and writes structured requirements.</dd></div>
  <div><dt>Check the gaps</dt><dd>Anything the brief wants that the documents can't support is flagged before an agent exists.</dd></div>
  <div><dt>Build and test</dt><dd>A prompt, retrieval settings, only the tools it needs, an output contract, and 20+ generated tests.</dd></div>
  <div><dt>Judge and fix</dt><dd>Code checks first, a different model second. Targeted fixes, at most three rounds, every change logged.</dd></div>
</dl>""",
        unsafe_allow_html=True,
    )
    st.write("")
    c1, c2, _ = st.columns([1, 1, 2])
    if c1.button("Build your own agent", key="go_build", type="primary", width="stretch"):
        st.switch_page(PAGES["build"])
    c2.link_button("Source on GitHub", REPO, width="stretch")

    st.markdown(
        """<h2 class="f-h2">Why the numbers can be trusted</h2>
<ul class="f-trust">
<li><b>Evidence is checked, not believed.</b> Every quote the guard relies on and every expected test fact must be found in the documents.</li>
<li><b>A tool needs two yeses.</b> The model has to justify it and a rule-based gate has to agree. Each run lists the tools it turned down.</li>
<li><b>Code judges first.</b> Refusals, facts, citations and tool calls are checked deterministically; the LLM judge only decides what code can't.</li>
<li><b>The judge is guarded against its biases.</b> It's a different model family from the agent, grades one fact or claim at a time on a truncated answer, never compares two answers, and is tested with planted good and bad answers every run.</li>
<li><b>30% of tests are held out.</b> The optimizer never sees them, so the holdout score on the hallmark is the honest one.</li>
<li><b>Fixes must earn their place.</b> A fix that doesn't improve the score is reverted, and a fix that quotes test answers is rejected.</li>
</ul>""",
        unsafe_allow_html=True,
    )
    footer()


def footer():
    m = load_config()["models"].get(detect_backend()[0], {})

    def first(x):
        x = (x[0] if isinstance(x, list) and x else x) or "-"
        return esc(str(x).replace("cerebras:", ""))

    models = f"Factory <code>{first(m.get('worker'))}</code> · agent <code>{first(m.get('agent', m.get('worker')))}</code> · judge <code>{first(m.get('judge'))}</code>, each with fallbacks when a free daily quota runs out.<br>" if m else ""
    st.markdown(f'<div class="f-foot">{models}Source, prompts and every run artifact: <a href="{REPO}">GitHub</a></div>', unsafe_allow_html=True)


def optimizer_html(r: dict) -> str:
    b_h, f_h = r["base"].get("holdout_pass_rate"), r["s"].get("holdout_pass_rate")
    rules = len(r["defn"].get("prompt_sections", {}).get("rules", []) or [])
    if b_h is not None and f_h is not None and round(b_h, 2) != round(f_h, 2):
        fig = f"{pct(b_h)} → {pct(f_h)} holdout"
    else:
        fig = f"{pct(f_h)} holdout, unchanged"
    if not r["iterations"]:
        text = "No fix rounds ran."
    elif r["kept"] == 0:
        text = f"It tried {plural(r['iterations'], 'round')} of fixes; none improved the score, so every one was reverted and the baseline agent is the one shipped."
    else:
        text = f"{r['kept']} of {plural(r['iterations'], 'round')} kept, adding {plural(rules, 'rule')} to the prompt. Every change is in the Changes tab."
    why = re.sub(r"\s*\(<[^)]*\)", "", r["stop"]).replace(" - ", ": ").replace("early stop: ", "")
    stop = f"<small>Why it stopped: {esc(clip(why, 150))}.</small>" if why else ""
    return f'<p class="f-chg"><strong>{esc(fig)}</strong>{esc(text)}{stop}</p>'


def declined_html(r: dict) -> str:
    rows = [f"<dt>{esc(f.get('topic', '?'))}</dt><dd>not in the documents, so it declines</dd>" for f in r["req"].get("groundability", {}).get("flagged", [])]
    rej = r["defn"].get("tools_rejected", [])
    if rej:
        overruled = sum(1 for t in rej if t.get("model_wanted_it"))
        rows.append(f"<dt>{plural(len(rej), 'tool')}</dt><dd>{esc(', '.join(t.get('name', '?') for t in rej))}: rejected"
                    + (f", {overruled} of them over the model's wish" if overruled else "") + "</dd>")
    return f'<dl class="f-dl">{"".join(rows)}</dl>' if rows else '<p class="f-chg">Nothing: every topic in the brief is covered and no tool was turned down.</p>'


def failing_html(r: dict, limit: int = 5) -> str:
    fails = [x for x in r["rows"] if not x["passed"]]
    if not fails:
        return '<p class="f-chg">Nothing. Every test passes.</p>'
    items = "".join(
        f'<li><code>{esc(x["id"])}</code><p>{esc(clip(x["question"], 110))}</p><small>{esc(CAT_LABEL.get(x["v"].get("category"), "Failed"))}: '
        f'{esc(fault_text(x["v"]))}{" · holdout test" if x["split"] == "holdout" else ""}</small></li>'
        for x in fails[:limit]
    )
    more = f'<p class="f-more">And {len(fails) - limit} more in the Tests tab.</p>' if len(fails) > limit else ""
    return f'<ul class="f-fail">{items}</ul>{more}'


def answer_html(answer: str, claims: list[str]) -> str:
    body = esc((answer or "(empty)").replace("**", ""))
    for c in claims:
        ec = esc(c.strip().rstrip("."))
        if len(ec) > 12 and ec in body:
            body = body.replace(ec, f"<mark>{ec}</mark>", 1)
    paras = [p.replace("\n", "<br>") for p in re.split(r"\n\s*\n", body) if p.strip()]
    return '<div class="f-ans">' + "".join(f"<p>{p}</p>" for p in paras) + "</div>"


def examiner_sheet(case: dict, res: dict) -> str:
    """B's examiner sheet: the six checks the judge made on one answer."""
    v, resp = res.get("verdict", {}), res.get("response", {})
    exp = case.get("expected", {})

    def cell(label, value, bad=False):
        return f'<div><span>{esc(label)}</span><span{" class=bad" if bad else ""}>{esc(value)}</span></div>'

    rh, ce = v.get("retrieval_hit"), v.get("cited_expected_source")
    facts = v.get("facts") or []
    found = sum(1 for f in facts if f.get("present"))
    should, did = bool(exp.get("should_refuse")), bool(resp.get("refused"))
    refused = ("yes, correctly" if did else "no, but it should have") if should else ("yes, wrongly" if did else "no, correctly")
    claims = v.get("unsupported_claims") or []
    return (
        '<div class="f-sheet">'
        + cell("Output contract", "valid" if v.get("contract_valid", True) else "broken", not v.get("contract_valid", True))
        + cell("Right documents found", "not checked" if rh is None else ("yes" if rh else "no"), rh is False)
        + cell("Cited the expected source", "not checked" if ce is None else ("yes" if ce else "no"), ce is False)
        + cell("Key facts", f"{found} of {len(facts)}" if facts else "none expected", bool(facts) and found < len(facts))
        + cell("Claims not in the excerpts", str(len(claims)), bool(claims))
        + cell("Declined", refused, should != did)
        + "</div>"
    )


def page_explore():
    runs = completed_runs()
    if not runs:
        st.info("No completed runs yet.")
        return
    run = run_switcher(runs, "explore_run", "sw")
    r = run_summary(run)
    s = r["s"]
    tools = [t.get("name", "?") for t in r["defn"].get("tools", [])]
    kind = f'{run_kind(run)[0]} · {plural(len(r["docs"]), "document")} · ' + (("tools: " + ", ".join(tools)) if tools else "no tools")
    st.markdown(
        f'<div class="f-head">{hallmark(r, strike=True)}<div><p class="f-kind">{esc(kind)}</p>'
        f'<h1 class="f-h1">{esc(r["name"])}</h1><p class="f-verdict">{verdict(r)}</p></div></div>'
        + (f'<details class="f-brief"><summary>The brief it was given</summary><p>{esc(r["brief"])}</p></details>' if r["brief"] else ""),
        unsafe_allow_html=True,
    )

    main, side = st.columns([1.55, 1], gap="large")
    with main:
        st.markdown('<h2 class="f-label top">Every test, as marked</h2>' + punch_strip(r), unsafe_allow_html=True)
    with side, st.container(key="f-aside"):
        st.markdown(
            '<h2 class="f-label top">Still failing</h2>' + failing_html(r)
            + '<h2 class="f-label">What the optimizer changed</h2>' + optimizer_html(r)
            + '<h2 class="f-label">Declined on purpose</h2>' + declined_html(r),
            unsafe_allow_html=True,
        )
        st.write("")
        if st.button("Ask this agent a question", key=f"ask_{run.name}", type="primary"):
            st.session_state.chat_run = run.name
            st.switch_page(PAGES["chat"])

    st.write("")
    tabs = st.tabs(["Scorecard", "Requirements", "Tests", "Changes", "Tournament & judge", "Agent", "Report", "Cost"])

    with tabs[0]:
        hist = r["hist"]
        if hist:
            st.markdown('<div class="f-stats">' + stat(pct(s.get("pass_rate")), "of all tests passed") + stat(pct(s.get("holdout_pass_rate")), "of holdout tests passed")
                        + stat(pct(s.get("answerable_fact_recall")), "of key facts recalled") + stat(pct(s.get("refusal_accuracy")), "of refusals correct") + "</div>", unsafe_allow_html=True)
            c1, c2 = st.columns(2, gap="large")
            with c1:
                st.markdown("**Pass rate per round**")
                chart_pass_rates(hist)
            with c2:
                st.markdown("**Failing tests by cause**")
                chart_failures(hist)
            st.markdown(md_file(run / "scorecard.md"))
            bt = s.get("by_type", {})
            if bt:
                st.markdown("**Final pass rate by test type**")
                chart_hbar({TYPE_LABEL.get(t, t): v.get("pass_rate", 0) for t, v in bt.items()})
        else:
            st.caption("No scorecards in this run.")

    with tabs[1]:
        req = r["req"]
        g = req.get("groundability", {})
        for f in g.get("flagged", []):
            st.warning(f"**{f.get('topic')}** was asked for in the brief but the documents don't support it ({f.get('why', 'no evidence')}). The agent declines it instead of guessing.", icon=":material/report:")
        st.markdown(md_file(run / "requirements.md") or "No requirements file.")
        if g.get("topics"):
            with st.expander("Evidence behind each topic (quotes checked against the documents)"):
                for t in g["topics"]:
                    note = t.get("note") or ""
                    st.markdown(f"**{t.get('topic')}** · `{t.get('verdict')}`" + (f" (model said `{t.get('model_verdict')}`)" if t.get("model_verdict") and t.get("model_verdict") != t.get("verdict") else "") + (f" · {note}" if note else ""))
                    for q in t.get("verified_quotes", [])[:3]:
                        st.caption(f"[{q.get('chunk_id')}] \"{q.get('quote')}\"")

    with tabs[2]:
        ev = r["evalset"]
        verdicts = {x.get("case_id"): x for x in r["final"].get("results", [])}
        rows = []
        for c in ev.get("cases", []):
            v = verdicts.get(c.get("id"), {}).get("verdict", {})
            exp = c.get("expected", {})
            rows.append({"id": c.get("id"), "result": ("Pass" if v.get("passed") else "Fail") if v else "–", "type": TYPE_LABEL.get(c.get("type"), c.get("type")),
                         "split": c.get("split", "dev"), "question": c.get("question", ""),
                         "cause": CAT_LABEL.get(v.get("category", ""), "") if v and not v.get("passed") else "",
                         "expected": "Decline" if exp.get("should_refuse") else "; ".join(exp.get("key_facts", []))})
        df = pd.DataFrame(rows)
        if df.empty:
            st.caption("No tests in this run.")
        else:
            counts = df.result.value_counts()
            st.markdown(f"{len(df)} generated tests: **{counts.get('Pass', 0)} pass**, {counts.get('Fail', 0)} fail. Tests were generated from the documents and their facts checked against the source text.")
            f1, f2, f3 = st.columns([2, 2, 1.3])
            types = f1.multiselect("Type", sorted(df.type.unique()), placeholder="All types")
            split = f2.multiselect("Split", sorted(df.split.unique()), placeholder="Dev and holdout")
            only_fail = f3.toggle("Failures only")
            view = df
            if types:
                view = view[view.type.isin(types)]
            if split:
                view = view[view.split.isin(split)]
            if only_fail:
                view = view[view.result == "Fail"]
            st.dataframe(view, hide_index=True, width="stretch", height=min(420, 38 + 35 * len(view)),
                         column_order=["id", "result", "question", "cause", "type", "split", "expected"],
                         column_config={"id": st.column_config.TextColumn("ID", width="small"), "result": st.column_config.TextColumn("Result", width="small"),
                                        "question": st.column_config.TextColumn("Question", width="large"), "cause": "Cause", "type": "Type", "split": "Split",
                                        "expected": st.column_config.TextColumn("Expected", width="medium")})
            if view.empty:
                st.caption("No tests match these filters.")
            else:
                qmap = dict(zip(df.id, df.question))
                ids = list(view.id)
                first_fail = next((i for i in ids if verdicts.get(i, {}).get("verdict", {}).get("passed") is False), ids[0])
                pick = st.selectbox("Look at one test", ids, index=ids.index(first_fail), format_func=lambda i: f"{i} · {clip(qmap.get(i, ''), 70)}")
                res = verdicts.get(pick)
                case = next((c for c in ev["cases"] if c.get("id") == pick), None)
                if res and case:
                    v, resp = res.get("verdict", {}), res.get("response", {})
                    exp = case.get("expected", {})
                    claims = v.get("unsupported_claims") or []
                    meta = f'{pick} · {TYPE_LABEL.get(case.get("type"), case.get("type"))} · {case.get("split", "dev")} test'
                    st.markdown(f'<p class="f-lab">{esc(meta)}</p><p class="f-q">{esc(case.get("question"))}</p>', unsafe_allow_html=True)
                    a, b = st.columns([1.15, 1], gap="large")
                    with a:
                        cites = resp.get("citations", [])
                        tools_used = "".join(f'<span class="chip">tool: {esc(t.get("name"))}</span>' for t in resp.get("tool_calls", []))
                        st.markdown(
                            f'<p class="f-lab">The agent answered{" (declined)" if resp.get("refused") else ""}</p>'
                            + answer_html(resp.get("answer"), claims)
                            + f'<div class="f-row">{chips(cites, "src", "no citations")}{tools_used}</div>'
                            + ('<p class="f-lab">Claims the excerpts don\'t support</p><ul class="f-claims">' + "".join(f"<li>{esc(c)}</li>" for c in claims) + "</ul>" if claims else ""),
                            unsafe_allow_html=True,
                        )
                    with b:
                        why = (f'<p class="f-why">Passed: {esc(v.get("reason") or "every check held")}.</p>' if v.get("passed")
                               else f'<p class="f-why bad"><b>Fault: {esc(CAT_LABEL.get(v.get("category"), "failed").lower())}.</b> {esc(fault_text(v))}.</p>')
                        st.markdown('<p class="f-lab">The judge marked</p>' + examiner_sheet(case, res) + why, unsafe_allow_html=True)
                        if v.get("tool_note"):
                            st.caption(v["tool_note"])
                    with st.expander("What it was expected to say"):
                        if exp.get("should_refuse"):
                            st.write("Decline: the documents don't cover this, or it's out of scope.")
                        else:
                            for f in exp.get("key_facts", []) or ["(answered from a live tool)"]:
                                st.markdown(f"- {f}")
                        st.caption(f"Source: {', '.join(exp.get('source_docs', [])) or '-'}" + (f" · tool: {exp['tool']}" if exp.get("tool") else ""))
                        if v.get("facts"):
                            st.dataframe(pd.DataFrame(v["facts"]).rename(columns={"fact": "Fact", "present": "Found", "by": "Checked by"}), hide_index=True, width="stretch")

    with tabs[3]:
        st.markdown(md_file(run / "changelog.md") or "No changes were made.")

    with tabs[4]:
        tour = load_json(run / "tournament.json")
        if tour and tour.get("candidates"):
            st.markdown(f"**Prompt tournament.** {len(tour['candidates'])} candidate prompts were scored on the same {tour.get('sample_size', '?')} dev tests. Winner: `{tour.get('winner')}`.")
            chart_hbar({c.get("label", "?"): c.get("pass_rate", 0) for c in tour["candidates"]}, height_per=38)
            for cp in tour.get("candidate_prompts", []):
                with st.expander(f"Candidate `{cp.get('label')}`"):
                    for k in ("role", "style", "answering_strategy"):
                        if cp.get(k):
                            st.write(cp[k])
        else:
            st.caption("No tournament in this run.")
        can = load_json(run / "judge_canaries.json")
        if can:
            ok = can.get("trustworthy")
            st.markdown(f"**Judge check.** Before grading, the judge is shown answers whose verdict is already known. It agreed with **{pct(can.get('agreement'))}** of them, so its verdicts {'can be trusted on this run' if ok else 'should be treated with caution on this run'}.")
            st.caption(can.get("note", ""))
            probes = pd.DataFrame(can.get("probes", []))
            if not probes.empty:
                st.dataframe(probes.rename(columns={"case_id": "Test", "good": "Accepted good answer", "bad": "Rejected bad answer", "padded_bad": "Rejected long padded answer"}), hide_index=True, width="stretch")

    with tabs[5]:
        d = r["defn"]
        rules = len(d.get("prompt_sections", {}).get("rules", []))
        st.markdown(f"**Model** `{d.get('model', '-')}` · **prompt** `{d.get('prompt_candidate', '-')}`" + (f" + {rules} optimizer rule(s)" if rules else ""))
        ret = d.get("retrieval", {})
        if ret:
            st.markdown("**Retrieval** " + " · ".join(f"{k.replace('_', ' ')} {v}" for k, v in ret.items() if k not in ("rationale", "query_expansions", "method")))
            if ret.get("rationale"):
                st.caption(ret["rationale"])
        st.markdown("**Tools attached**")
        if d.get("tools"):
            for t in d["tools"]:
                st.markdown(f"- `{t.get('name')}` - {t.get('justification', '')}")
        else:
            st.markdown("- none: the brief needs no tool")
        if d.get("tools_rejected"):
            with st.expander("Tools rejected, and why"):
                for t in d["tools_rejected"]:
                    st.markdown(f"- `{t.get('name')}`" + (" **(model wanted it, the gate blocked it)**" if t.get("model_wanted_it") else "") + f": {'; '.join(t.get('reasons', []))}")
        if ret.get("query_expansions"):
            with st.expander("Query expansions"):
                st.json(ret["query_expansions"])
        with st.expander("System prompt", expanded=False):
            st.code(d.get("system_prompt", ""), language="markdown", wrap_lines=True)
        st.download_button("Download agent_definition.json", json.dumps(d, indent=2), file_name=f"{run.name}_agent_definition.json", icon=":material/download:")

    with tabs[6]:
        st.markdown(md_file(run / "report.md") or "No report.")

    with tabs[7]:
        led = r["ledger"]
        if led:
            st.markdown('<div class="f-stats">' + stat(f"{led.get('total_calls', 0):,}", "LLM calls") + stat(f"{led.get('total_tokens', 0):,}", "tokens (uncached)")
                        + stat(f"{led.get('elapsed_seconds', 0) / 60:.0f} min", "wall clock") + stat(f"{led.get('cached_calls', 0):,}", "answered from cache") + "</div>", unsafe_allow_html=True)
            stages = pd.DataFrame(led.get("by_stage", {})).T
            if not stages.empty:
                stages.index.name = "stage"
                st.dataframe(stages.sort_values("tokens_in", ascending=False) if "tokens_in" in stages else stages, width="stretch")
        else:
            st.caption("No cost ledger in this run.")


def page_chat():
    runs = sorted((p for p in RUNS.iterdir() if p.is_dir() and (p / "agent_definition.json").exists()), key=lambda p: ({"hr": 0, "spares": 1, "rehearsal": 2}.get(p.name, 9), p.name)) if RUNS.exists() else []
    if not runs:
        st.info("No agents yet. Build one on the Build page.")
        return
    run = run_switcher(runs, "chat_run", "ch")
    r = run_summary(run)
    live = backend_ok()

    agent = None
    if live:
        from forgeai.runner import Agent

        if st.session_state.get("agent_path") != str(run):
            try:
                st.session_state.agent = Agent.load(run, get_llm())
            except Exception as e:  # a broken or partial run must not take the page down
                st.error(f"This agent could not be loaded: {e}")
                return
            st.session_state.agent_path = str(run)
            st.session_state.history = []
        agent = st.session_state.agent
    st.session_state.setdefault("history", [])
    if not live:
        st.session_state.history = []

    tools = agent.tool_names if agent else [t.get("name", "?") for t in r["defn"].get("tools", [])]
    docs = [d.id for d in agent.docs] if agent else r["docs"]
    flagged = [f.get("topic", "?") for f in r["req"].get("groundability", {}).get("flagged", [])]
    page_head(f"Chat · {run_kind(run)[0]}", r["name"],
              f"Answers only from its {plural(len(docs), 'document')}, and cites the excerpt each answer came from.")

    main, side = st.columns([1.9, 1], gap="large")
    with side, st.container(key="f-aside"):
        st.markdown(
            '<h2 class="f-label top">Documents</h2>' + f'<div class="f-row">{chips(docs, "src", "none")}</div>'
            + '<h2 class="f-label">Tools</h2>' + f'<div class="f-row">{chips(tools, "ok", "none: it needs no tool")}</div>'
            + ('<h2 class="f-label">It declines</h2>' + f'<div class="f-row">{chips(flagged, "warn")}</div>' if flagged else ""),
            unsafe_allow_html=True,
        )
    with main:
        st.write("")
        if not live:
            st.markdown('<p class="f-off">Chat is switched off on this copy: no model key is set on the server, so the agent can\'t answer. '
                        "Its documents, tools and test questions are all here, and every graded answer is on its run page.</p>", unsafe_allow_html=True)
            st.write("")
        cases = r["evalset"].get("cases", [])
        answerable = [c["question"] for c in cases if c.get("type") in ("single", "cross", "tool")][:4]
        examples = answerable + [c["question"] for c in cases if c.get("type") in ("refusal", "not_in_docs")][:2]
        if examples and not st.session_state.history:
            st.markdown('<p class="f-note">Questions taken from its generated tests.' + (" The last two are ones it should decline." if len(examples) > len(answerable) else "") + "</p>",
                        unsafe_allow_html=True)
            box = st.container(key="f-ex")
            for i, q in enumerate(examples[:6]):
                if box.button(clip(q, 90), key=f"ex{run.name}{i}", width="stretch", help=q, disabled=not live):
                    st.session_state.pending_q = q
                    st.rerun()

        for turn in st.session_state.history:
            st.chat_message("user").write(turn["question"])
            render_answer(turn["res"])

        used = len(st.session_state.history)
        if used and st.button("Clear conversation", icon=":material/refresh:"):
            st.session_state.history = []
            st.rerun()

    if not live:
        st.chat_input("Chat is off: no model key on this server", disabled=True)
        return
    q = st.chat_input("Ask a question" if used < CHAT_LIMIT else f"Limit of {CHAT_LIMIT} questions per session reached", disabled=used >= CHAT_LIMIT)
    q = q or st.session_state.pop("pending_q", None)
    if q:
        q = q.strip()[:1000]
        with main:
            st.chat_message("user").write(q)
            with st.spinner("Searching the documents..."):
                try:
                    hist = [{"question": t["question"], "answer": t["res"]["answer"]} for t in st.session_state.history]
                    res = agent.ask(q, hist, stage="chat", enforce_budget=False)
                except LLMError as e:
                    st.error(str(e))
                    return
                except Exception as e:
                    st.error(f"Something went wrong while answering: {e}")
                    return
        st.session_state.history.append({"question": q, "res": res})
        st.rerun()  # redraw from history: hides the example buttons, shows "Clear conversation"


def render_answer(res: dict):
    with st.chat_message("assistant"):
        st.write(res.get("answer") or "(no answer)")
        tags = []
        if res.get("refused"):
            tags.append('<span class="chip warn">declined</span>')
        tags += [f'<span class="chip src">{esc(c)}</span>' for c in res.get("citations", [])]
        tags += [f'<span class="chip">tool: {esc(t.get("name"))}</span>' for t in res.get("tool_calls", [])]
        if not res.get("contract_valid", True):
            tags.append(f'<span class="chip warn">format problem: {esc(clip("; ".join(res.get("contract_errors", [])), 80))}</span>')
        if tags:
            st.markdown(f'<div class="f-row">{"".join(tags)}</div>', unsafe_allow_html=True)
        ctx = res.get("context", {})
        cited = [c for c in res.get("citations", []) if c in ctx]
        if cited or res.get("tool_calls"):
            with st.expander("Sources"):
                for c in cited:
                    st.markdown(f"**{c}**")
                    st.caption(clip(ctx[c], 1200))
                for t in res.get("tool_calls", []):
                    st.markdown(f"**tool: {t.get('name')}** `{json.dumps(t.get('args', {}))}`")
                    st.json(t.get("result"), expanded=False)


def safe_run_name(name: str) -> str:
    """Never let a build overwrite a committed demo run or another reviewer's run."""
    safe = re.sub(r"[^a-zA-Z0-9_-]", "-", name).strip("-")[:40] or "my-agent"
    if safe.lower() in PROTECTED or (RUNS / safe).exists():
        safe = f"{safe}-{time.strftime('%m%d-%H%M%S')}"
    return safe


def page_build():
    page_head("Factory", "Build an agent", "Write a brief, add documents, and ForgeAI does the rest. In interactive mode it asks you up to five questions and lets you approve the requirements before it builds.")
    st.write("")
    if not backend_ok():
        st.markdown('<p class="f-off">Building is switched off on this copy: no model key is set on the server (GROQ_API_KEY or CEREBRAS_API_KEY). '
                    "The three finished runs are on the Runs page.</p>", unsafe_allow_html=True)
        return
    code = os.environ.get("FORGEAI_ACCESS_CODE")
    if code and not st.session_state.get("unlocked"):
        st.markdown('<p class="f-off">A build makes a few thousand model calls on the host\'s free quota, so this page needs the reviewer access code. '
                    "Browsing runs and chatting with agents don't.</p>", unsafe_allow_html=True)
        st.write("")
        with st.form("unlock"):
            entered = st.text_input("Access code", type="password")
            if st.form_submit_button("Unlock", type="primary"):
                if entered.strip() == code:
                    st.session_state.unlocked = True
                    st.rerun()
                st.error("That code isn't right.")
        return

    b = st.session_state.setdefault("build", {"step": "input"})
    if b["step"] == "input":
        brief = st.text_area("Brief", height=140, max_chars=3000, placeholder="I need an assistant that answers HR policy questions for shore staff...", help="One paragraph: who it's for, what it should answer, what it must not do.")
        files = st.file_uploader("Documents", accept_multiple_files=True, type=["pdf", "md", "txt", "csv", "json", "html", "htm", "docx"], help="PDF, Markdown, text, CSV, JSON, HTML or Word. Up to 50 MB each.")
        name = st.text_input("Run name", value="my-agent", max_chars=40)
        mode = st.radio("Mode", ["Interactive", "Unattended"], horizontal=True, captions=["Answer questions, approve requirements", "Defaults recorded as assumptions"])
        ready = bool(brief.strip()) and bool(files)
        if not ready:
            st.caption("Add a brief and at least one document to start.")
        if st.button("Start", type="primary", disabled=not ready):
            safe = safe_run_name(name)
            docs_dir = UPLOADS / safe
            docs_dir.mkdir(parents=True, exist_ok=True)
            for f in files:
                (docs_dir / Path(f.name).name).write_bytes(f.getbuffer())
            b.update(brief=brief.strip(), docs=str(docs_dir), name=safe, unattended=mode == "Unattended")
            b["step"] = "build" if b["unattended"] else "questions"
            st.rerun()

    elif b["step"] == "questions":
        if "qa" not in b:
            with st.spinner("Reading the documents and preparing questions..."):
                from forgeai.pipeline import draft_questions

                try:
                    b["qa"] = draft_questions(b["brief"], b["docs"], get_llm().fresh_run())
                except Exception as e:
                    st.error(f"Couldn't prepare the questions: {e}")
                    if st.button("Start over"):
                        st.session_state.build = {"step": "input"}
                        st.rerun()
                    return
        st.markdown(f'<h2 class="f-h2" style="margin-top:16px">A few questions ({len(b["qa"])} of at most 5)</h2><p class="f-note">Each answer is pre-filled with ForgeAI\'s best guess from the brief. Change what\'s wrong.</p>', unsafe_allow_html=True)
        with st.form("qa"):
            answers = []
            for i, x in enumerate(b["qa"]):
                st.markdown(f"**{i + 1}. {x.get('question', '')}**")
                if x.get("why"):
                    st.caption(x["why"])
                answers.append(st.text_area("Answer", value=x.get("answer", ""), key=f"ans{i}", label_visibility="collapsed", height=68))
            if st.form_submit_button("Write the requirements", type="primary"):
                b["answers"] = answers
                b["step"] = "requirements"
                st.rerun()

    elif b["step"] == "requirements":
        if "req" not in b:
            with st.status("Writing requirements and checking them against the documents...", expanded=True) as s:
                from forgeai.pipeline import build

                try:
                    out = build(b["brief"], b["docs"], RUNS / b["name"], get_llm().fresh_run(), unattended=True, preset_answers=b["answers"], stop_after_requirements=True, log=s.write)
                except Exception as e:
                    s.update(label="Couldn't write the requirements", state="error")
                    st.error(str(e))
                    if st.button("Start over"):
                        st.session_state.build = {"step": "input"}
                        st.rerun()
                    return
                b["req"] = out["requirements"]
                s.update(label="Requirements ready for review", state="complete", expanded=False)
        req = b["req"]
        st.markdown('<h2 class="f-h2" style="margin-top:16px">Review the requirements</h2><p class="f-note">Nothing is built until you approve.</p>', unsafe_allow_html=True)
        for f in req.get("groundability", {}).get("flagged", []):
            st.warning(f"**{f.get('topic')}** can't be answered from these documents, so the agent will decline it. ({f.get('why', '')})")
        from forgeai.intake import render_requirements_md

        with st.expander("Requirements", expanded=True):
            st.markdown(md_file_text(render_requirements_md(req)))
        edited = st.text_area("Edit as JSON (optional)", json.dumps({k: req[k] for k in ("scope", "audience", "tone", "must_answer", "must_refuse", "capabilities", "escalation") if k in req}, indent=2), height=280)
        c1, c2 = st.columns(2)
        if c1.button("Approve and build", type="primary", width="stretch"):
            try:
                patch = json.loads(edited)
                if not isinstance(patch, dict):
                    raise ValueError("the top level must be an object")
            except ValueError as e:
                st.error(f"That JSON isn't valid: {e}")
                st.stop()
            req.update(patch)
            req["approved_by"] = "requester (web UI)"
            b["approved"] = req
            b["step"] = "build"
            st.rerun()
        if c2.button("Start over", width="stretch"):
            st.session_state.build = {"step": "input"}
            st.rerun()

    elif b["step"] == "build":
        from forgeai.pipeline import build

        st.caption("Keep this tab open. On free-tier rate limits a build takes 20 to 40 minutes.")
        with st.status("Building, testing and improving the agent...", expanded=True) as s:
            try:
                res = build(b["brief"], b["docs"], RUNS / b["name"], get_llm().fresh_run(), unattended=True, approved_requirements=b.get("approved"), log=s.write)
                s.update(label=f"Done: {pct(res['scorecard']['pass_rate'])} of tests pass, {pct(res['scorecard']['holdout_pass_rate'])} on holdout", state="complete", expanded=False)
                b["step"] = "done"
                b["result"] = res
            except Exception as e:
                s.update(label="The build stopped", state="error")
                st.error(str(e))
                if st.button("Start over"):
                    st.session_state.build = {"step": "input"}
                    st.rerun()
                return
        st.rerun()

    elif b["step"] == "done":
        sc = b["result"].get("scorecard", {})
        st.success(f"Agent built. {pct(sc.get('pass_rate'))} of tests pass, {pct(sc.get('holdout_pass_rate'))} on holdout. {b['result'].get('stop_reason', '')}")
        c1, c2, c3 = st.columns(3)
        if c1.button("Open the run", type="primary", width="stretch"):
            st.session_state.explore_run = b["name"]
            st.switch_page(PAGES["explore"])
        if c2.button("Chat with it", width="stretch"):
            st.session_state.chat_run = b["name"]
            st.switch_page(PAGES["chat"])
        if c3.button("Build another", width="stretch"):
            st.session_state.build = {"step": "input"}
            st.rerun()


PAGES = {
    "overview": st.Page(page_overview, title="Overview", icon=":material/home:", default=True),
    "explore": st.Page(page_explore, title="Runs", icon=":material/query_stats:", url_path="explore"),
    "chat": st.Page(page_chat, title="Chat", icon=":material/forum:", url_path="chat"),
    "build": st.Page(page_build, title="Build", icon=":material/construction:", url_path="build"),
}

pg = st.navigation(list(PAGES.values()), position="hidden")
# Own top bar: Streamlit's top navigation collapses into a hidden sidebar on phones.
with st.container(key="f-nav", horizontal=True):
    st.markdown('<p class="f-brand">ForgeAI</p>', unsafe_allow_html=True)
    for p in PAGES.values():
        st.page_link(p, label=p.title)
cur = next((i for i, p in enumerate(PAGES.values()) if p.title == pg.title), 0)
st.html(f"<style>.st-key-f-nav > div:nth-child({cur + 2}) [data-testid='stPageLink-NavLink']{{box-shadow:inset 0 -3px 0 {GOLD}}}"
        f".st-key-f-nav > div:nth-child({cur + 2}) [data-testid='stPageLink-NavLink'] p{{color:{INK};font-weight:650}}</style>")
pg.run()
