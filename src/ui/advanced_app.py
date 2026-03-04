import os
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from config.settings import settings
from src.auth.auth_manager import get_auth_manager
from src.retrieval.advanced_rag_pipeline import AdvancedRAGPipeline
from src.utils.logger import logger
from src.utils.models import ChatRequest, DocumentStatus

st.set_page_config(
    page_title="NeuralRAG · AI Knowledge Engine",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=Syne:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
:root {
  --bg-deep:#04060d;--bg-mid:#080d1a;--bg-card:#0c1526;
  --border:rgba(99,196,255,0.12);--border-glow:rgba(99,196,255,0.35);
  --neon-cyan:#63c4ff;--neon-blue:#4f8eff;--neon-violet:#a855f7;
  --neon-green:#00ffa3;--neon-amber:#ffb830;
  --text-primary:#e8f0ff;--text-muted:#8899bb;--text-dim:#4a5a7a;
  --radius-card:18px;--radius-btn:10px;
  --glow-cyan:0 0 20px rgba(99,196,255,0.25),0 0 60px rgba(99,196,255,0.08);
}
*,*::before,*::after{margin:0;padding:0;box-sizing:border-box}
html,body,[class*="css"],.stApp{font-family:'Space Grotesk',sans-serif;background:var(--bg-deep)!important;color:var(--text-primary);-webkit-font-smoothing:antialiased}
[data-testid="stAppViewContainer"]{background:var(--bg-deep)!important;background-image:radial-gradient(ellipse 80% 50% at 20% 0%,rgba(79,142,255,0.07) 0%,transparent 60%),radial-gradient(ellipse 60% 40% at 80% 100%,rgba(168,85,247,0.06) 0%,transparent 60%),repeating-linear-gradient(0deg,transparent,transparent 79px,rgba(99,196,255,0.025) 80px),repeating-linear-gradient(90deg,transparent,transparent 79px,rgba(99,196,255,0.025) 80px)!important}
[data-testid="stAppViewContainer"] [data-testid="block-container"]{padding:0.5rem 1.5rem 2rem;max-width:1240px;margin:0 auto}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#060c1a 0%,#04080f 100%)!important;border-right:1px solid var(--border)!important;box-shadow:4px 0 40px rgba(0,0,0,0.6)}
h1,h2,h3,h4{font-family:'Syne',sans-serif;letter-spacing:-0.02em}
hr{border:none;border-top:1px solid var(--border);margin:1rem 0}
.user-profile{display:flex;align-items:center;gap:.875rem;padding:.875rem 1rem;background:linear-gradient(135deg,rgba(99,196,255,0.06),rgba(79,142,255,0.04));border:1px solid var(--border);border-radius:var(--radius-card);margin-bottom:1.25rem;position:relative;overflow:hidden}
.user-profile::before{content:'';position:absolute;top:0;left:0;right:0;height:1px;background:linear-gradient(90deg,transparent,var(--neon-cyan),transparent);opacity:.5}
.user-avatar{width:42px;height:42px;border-radius:12px;background:linear-gradient(135deg,var(--neon-cyan),var(--neon-violet));display:flex;align-items:center;justify-content:center;color:#fff;font-weight:700;font-size:1rem;box-shadow:var(--glow-cyan);flex-shrink:0}
.user-name{font-weight:600;color:var(--text-primary);font-size:.9rem}
.user-status{font-size:.72rem;color:var(--neon-green);display:flex;align-items:center;gap:.3rem}
.user-status::before{content:'';width:6px;height:6px;border-radius:50%;background:var(--neon-green);box-shadow:0 0 6px var(--neon-green);animation:pdot 2s ease-in-out infinite}
@keyframes pdot{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.6;transform:scale(.85)}}
.sb-label{font-family:'Syne',sans-serif;font-size:.68rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:var(--text-dim);margin-bottom:.5rem;padding-left:.25rem}
.pb{display:inline-flex;align-items:center;gap:.4rem;padding:.35rem .85rem;border-radius:8px;font-size:.76rem;font-weight:600;border:1px solid}
.pb-groq{background:rgba(0,255,163,0.08);border-color:rgba(0,255,163,0.25);color:var(--neon-green)}
.pb-gemini{background:rgba(79,142,255,0.08);border-color:rgba(79,142,255,0.25);color:var(--neon-blue)}
.pb-openrouter{background:rgba(168,85,247,0.08);border-color:rgba(168,85,247,0.25);color:var(--neon-violet)}
.pb-unknown{background:rgba(99,196,255,0.06);border-color:var(--border);color:var(--text-muted)}
[data-testid="stToggle"] label{color:var(--text-muted)!important;font-size:.85rem!important}
.stButton button{font-family:'Space Grotesk',sans-serif!important;font-weight:600!important;border-radius:var(--radius-btn)!important;border:1px solid var(--border)!important;background:rgba(99,196,255,0.05)!important;color:var(--text-muted)!important;transition:all .2s ease!important;font-size:.82rem!important}
.stButton button:hover{border-color:var(--border-glow)!important;color:var(--neon-cyan)!important;background:rgba(99,196,255,0.1)!important;box-shadow:var(--glow-cyan)!important}
.stButton button[kind="primary"]{background:linear-gradient(135deg,rgba(99,196,255,0.18),rgba(79,142,255,0.15))!important;border-color:rgba(99,196,255,0.4)!important;color:var(--neon-cyan)!important}
.stButton button[kind="primary"]:hover{background:linear-gradient(135deg,rgba(99,196,255,0.28),rgba(79,142,255,0.22))!important;box-shadow:var(--glow-cyan)!important}
.stTextInput input,.stTextArea textarea,.stNumberInput input{background:rgba(8,13,26,0.8)!important;border:1px solid var(--border)!important;border-radius:10px!important;color:var(--text-primary)!important;font-family:'Space Grotesk',sans-serif!important;font-size:.9rem!important}
.stTextInput input:focus,.stTextArea textarea:focus{border-color:var(--border-glow)!important;box-shadow:0 0 0 2px rgba(99,196,255,0.12)!important}
.stTextInput label,.stTextArea label,.stSelectbox label,.stNumberInput label{color:var(--text-muted)!important;font-size:.8rem!important}
.stSelectbox div[data-baseweb="select"]>div{background:rgba(8,13,26,0.8)!important;border:1px solid var(--border)!important;border-radius:10px!important;color:var(--text-primary)!important}
[data-baseweb="popover"] ul{background:var(--bg-card)!important;border:1px solid var(--border)!important}
[data-baseweb="popover"] li{color:var(--text-primary)!important}
[data-baseweb="popover"] li:hover{background:rgba(99,196,255,0.1)!important}
[data-testid="stFileUploader"]{background:rgba(8,13,26,0.6)!important;border:1px dashed var(--border)!important;border-radius:12px!important}
[data-testid="stFileUploader"] label{color:var(--text-muted)!important}
[data-testid="stMetric"]{background:var(--bg-card)!important;border:1px solid var(--border)!important;border-radius:14px!important;padding:1rem!important;position:relative;overflow:hidden}
[data-testid="stMetric"]::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:linear-gradient(90deg,var(--neon-cyan),var(--neon-blue));opacity:.6}
[data-testid="stMetricLabel"]{color:var(--text-muted)!important;font-size:.75rem!important}
[data-testid="stMetricValue"]{font-family:'Syne',sans-serif!important;color:var(--neon-cyan)!important;font-size:1.6rem!important}
[data-testid="stMetricDelta"]{color:var(--neon-green)!important}
.stTabs [data-baseweb="tab-list"]{background:var(--bg-card)!important;border-radius:12px!important;padding:.3rem!important;gap:.25rem!important;border:1px solid var(--border)!important;margin-bottom:1.5rem!important}
.stTabs [data-baseweb="tab"]{border-radius:8px!important;font-family:'Space Grotesk',sans-serif!important;font-weight:500!important;color:var(--text-muted)!important;font-size:.85rem!important;padding:.5rem 1.1rem!important}
.stTabs [aria-selected="true"]{background:linear-gradient(135deg,rgba(99,196,255,0.15),rgba(79,142,255,0.12))!important;color:var(--neon-cyan)!important;box-shadow:inset 0 0 0 1px rgba(99,196,255,0.25)!important}
[data-testid="stChatMessage"]{background:var(--bg-card)!important;border:1px solid var(--border)!important;border-radius:16px!important;padding:1.25rem!important;margin:.75rem 0!important}
[data-testid="stChatMessageContent"]{color:var(--text-primary)!important;font-size:.95rem!important;line-height:1.65!important}
[role="progressbar"]{background:rgba(99,196,255,0.08)!important;border-radius:999px!important}
[role="progressbar"]>div{background:linear-gradient(90deg,var(--neon-cyan),var(--neon-blue))!important;border-radius:999px!important}
.streamlit-expanderHeader{background:var(--bg-card)!important;border:1px solid var(--border)!important;border-radius:10px!important;color:var(--text-muted)!important;font-size:.82rem!important}
.streamlit-expanderContent{background:rgba(8,13,26,0.5)!important;border:1px solid var(--border)!important;border-top:none!important;border-radius:0 0 10px 10px!important}
[data-testid="stAlert"]{border-radius:10px!important}
[data-testid="stCaptionContainer"]{color:var(--text-dim)!important;font-size:.75rem!important}
.hud-header{display:flex;align-items:center;justify-content:space-between;padding:1.25rem 0 .75rem;flex-wrap:wrap;gap:.75rem;border-bottom:1px solid var(--border);margin-bottom:1.25rem}
.hud-brand{display:flex;align-items:center;gap:.75rem}
.hud-logo{width:44px;height:44px;border-radius:14px;background:linear-gradient(135deg,var(--neon-cyan) 0%,var(--neon-blue) 50%,var(--neon-violet) 100%);display:flex;align-items:center;justify-content:center;font-size:1.4rem;box-shadow:var(--glow-cyan)}
.hud-title{font-family:'Syne',sans-serif;font-size:1.6rem;font-weight:800;background:linear-gradient(135deg,var(--neon-cyan) 0%,var(--neon-blue) 60%,var(--neon-violet) 100%);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;letter-spacing:-.03em;line-height:1}
.hud-version{font-size:.7rem;color:var(--text-dim);font-family:'JetBrains Mono',monospace;letter-spacing:.05em;margin-top:2px}
.hud-pills{display:flex;flex-wrap:wrap;gap:.4rem;align-items:center}
.hp{display:inline-flex;align-items:center;gap:.35rem;padding:.28rem .7rem;border-radius:6px;font-size:.7rem;font-weight:600;letter-spacing:.03em;border:1px solid}
.hp-cyan{background:rgba(99,196,255,0.08);border-color:rgba(99,196,255,0.25);color:var(--neon-cyan)}
.hp-green{background:rgba(0,255,163,0.07);border-color:rgba(0,255,163,0.2);color:var(--neon-green)}
.hp-violet{background:rgba(168,85,247,0.08);border-color:rgba(168,85,247,0.25);color:var(--neon-violet)}
.hp-amber{background:rgba(255,184,48,0.08);border-color:rgba(255,184,48,0.25);color:var(--neon-amber)}
.hp-blue{background:rgba(79,142,255,0.08);border-color:rgba(79,142,255,0.25);color:var(--neon-blue)}
.src-card{background:rgba(8,13,26,0.7);border:1px solid var(--border);border-left:3px solid var(--neon-cyan);border-radius:0 12px 12px 0;padding:.875rem 1rem;margin:.5rem 0;font-size:.85rem}
.src-title{font-weight:600;color:var(--neon-cyan);margin-bottom:.4rem;font-size:.8rem}
.src-preview{color:var(--text-muted);line-height:1.55}
.src-bar-wrap{display:flex;align-items:center;gap:.6rem;margin:.4rem 0}
.src-bar-bg{flex:1;height:4px;background:rgba(99,196,255,0.1);border-radius:999px;overflow:hidden}
.src-bar-fill{height:4px;border-radius:999px;background:linear-gradient(90deg,var(--neon-cyan),var(--neon-blue))}
.src-score{font-family:'JetBrains Mono',monospace;font-size:.72rem;color:var(--text-dim);min-width:40px}
.conf-badge{display:inline-flex;align-items:center;gap:.3rem;font-size:.72rem;font-weight:600;padding:.2rem .65rem;border-radius:6px;border:1px solid}
.cb-high{background:rgba(0,255,163,0.08);border-color:rgba(0,255,163,0.25);color:var(--neon-green)}
.cb-medium{background:rgba(255,184,48,0.08);border-color:rgba(255,184,48,0.25);color:var(--neon-amber)}
.cb-low{background:rgba(255,80,80,0.08);border-color:rgba(255,80,80,0.25);color:#ff6b6b}
.cite-chip{display:inline-flex;align-items:center;gap:4px;font-size:.72rem;font-weight:600;padding:3px 9px;border-radius:6px;border:1px solid;white-space:nowrap;cursor:default;margin:2px}
.cc-kb{background:rgba(0,255,163,0.07);border-color:rgba(0,255,163,0.2);color:var(--neon-green)}
.cc-web{background:rgba(79,142,255,0.07);border-color:rgba(79,142,255,0.25);color:var(--neon-blue)}
.doc-item{display:flex;align-items:flex-start;gap:.75rem;padding:.7rem .875rem;background:rgba(8,13,26,0.6);border:1px solid var(--border);border-radius:10px;margin:.4rem 0}
.doc-name{font-weight:600;color:var(--text-primary);font-size:.82rem}
.doc-meta{color:var(--text-dim);font-size:.75rem;margin-top:2px}
.prov-row{display:flex;align-items:center;justify-content:space-between;padding:.875rem 1rem;background:var(--bg-card);border:1px solid var(--border);border-radius:12px;margin:.4rem 0;flex-wrap:wrap;gap:.75rem}
.prov-name{font-weight:700;color:var(--text-primary);font-size:.88rem}
.prov-stat{font-family:'JetBrains Mono',monospace;font-size:.75rem;color:var(--text-dim)}
.dot-ok{display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--neon-green);box-shadow:0 0 8px var(--neon-green);margin-right:6px}
.dot-err{display:inline-block;width:8px;height:8px;border-radius:50%;background:#ff5050;box-shadow:0 0 8px #ff5050;margin-right:6px}
.action-item{padding:.875rem 1rem;background:var(--bg-card);border:1px solid var(--border);border-radius:12px;margin:.5rem 0;border-left:3px solid var(--neon-amber)}
.action-item.immediate{border-left-color:#ff5050}
.action-item.this_month{border-left-color:var(--neon-green)}
.action-rank{font-weight:700;font-size:.8rem;color:var(--text-muted);margin-bottom:.35rem}
.action-issue{font-size:.88rem;color:var(--text-primary);font-weight:600;margin-bottom:.2rem}
.action-fix{font-size:.78rem;color:var(--text-dim)}
.settings-panel{background:var(--bg-card);border:1px solid var(--border);border-radius:16px;padding:1.25rem;margin:.5rem 0 1rem;position:relative;overflow:hidden}
.settings-panel::before{content:'';position:absolute;top:0;left:0;right:0;height:1px;background:linear-gradient(90deg,transparent,var(--neon-violet),transparent);opacity:.35}
.settings-title{font-family:'Syne',sans-serif;font-size:.82rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--neon-violet);margin-bottom:1rem;display:flex;align-items:center;gap:.5rem}
.landing-scene{min-height:100vh;display:flex;align-items:center;justify-content:center;padding:2rem 1.5rem;position:relative}
.landing-eyebrow{display:inline-flex;align-items:center;gap:.5rem;padding:.35rem 1rem;border-radius:999px;border:1px solid rgba(99,196,255,0.25);background:rgba(99,196,255,0.06);font-size:.75rem;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--neon-cyan);margin-bottom:1.5rem}
.edot{width:6px;height:6px;border-radius:50%;background:var(--neon-green);box-shadow:0 0 6px var(--neon-green);animation:pdot 2s ease-in-out infinite}
.landing-h1{font-family:'Syne',sans-serif;font-size:clamp(2.4rem,5vw,3.8rem);font-weight:800;line-height:1.05;letter-spacing:-.04em;margin-bottom:1.25rem}
.grad{background:linear-gradient(135deg,var(--neon-cyan) 0%,var(--neon-blue) 50%,var(--neon-violet) 100%);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
.landing-sub{font-size:1.05rem;color:var(--text-muted);max-width:30rem;line-height:1.65;margin-bottom:2rem}
.lf-item{display:flex;align-items:center;gap:.5rem;font-size:.85rem;color:var(--text-muted);margin:.3rem 0}
.lf-item::before{content:'⬡';color:var(--neon-cyan);font-size:.7rem}
.auth-surface{background:var(--bg-card);border:1px solid var(--border);border-radius:20px;padding:1.75rem 1.5rem;position:relative;overflow:hidden;box-shadow:0 24px 60px rgba(0,0,0,0.5)}
.auth-surface::before{content:'';position:absolute;top:0;left:0;right:0;height:1px;background:linear-gradient(90deg,transparent,var(--neon-cyan),transparent);opacity:.4}
.vis-card{background:var(--bg-card);border:1px solid var(--border);border-radius:20px;padding:1.5rem;box-shadow:0 30px 60px rgba(0,0,0,0.5),var(--glow-cyan);position:relative;overflow:hidden}
.vis-card::before{content:'';position:absolute;top:0;left:0;right:0;height:1px;background:linear-gradient(90deg,transparent,var(--neon-cyan),transparent);opacity:.5}
.vis-card-top{display:flex;align-items:center;justify-content:space-between;margin-bottom:1.25rem}
.vis-bot{width:54px;height:54px;border-radius:16px;background:linear-gradient(135deg,rgba(99,196,255,0.3),rgba(168,85,247,0.3));border:1px solid rgba(99,196,255,0.3);display:flex;align-items:center;justify-content:center;font-size:1.6rem;box-shadow:var(--glow-cyan)}
.vis-live{display:flex;align-items:center;gap:.45rem;font-size:.72rem;font-weight:600;color:var(--neon-green);letter-spacing:.05em}
.vldot{width:7px;height:7px;border-radius:50%;background:var(--neon-green);box-shadow:0 0 8px var(--neon-green);animation:pdot 1.5s ease-in-out infinite}
.vis-metric{padding:.75rem .875rem;background:rgba(8,13,26,0.6);border:1px solid var(--border);border-radius:10px;margin-bottom:.6rem}
.vm-label{font-size:.7rem;color:var(--text-dim);margin-bottom:3px}
.vm-val{font-family:'Syne',sans-serif;font-size:1.1rem;font-weight:700;color:var(--neon-cyan)}
.fb-surface{background:var(--bg-card);border:1px solid rgba(255,80,80,0.25);border-radius:14px;padding:1.25rem;margin:.75rem 0}
@media(max-width:768px){.hud-title{font-size:1.2rem}.landing-h1{font-size:2rem}}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


_PIPELINE_CACHE: dict = {}


def get_pipeline() -> AdvancedRAGPipeline:
    user_id = st.session_state.get("user_id", "anon")
    if user_id not in _PIPELINE_CACHE:
        _PIPELINE_CACHE[user_id] = AdvancedRAGPipeline(
            enable_reranking=True, enable_streaming=True, max_context_tokens=3000,
        )
    st.session_state.pipeline = _PIPELINE_CACHE[user_id]
    return _PIPELINE_CACHE[user_id]


def init_state():
    defaults = {
        "authenticated": True, "user_id": "admin_uuid", "username": "admin",
        "pipeline": None, "messages": [], "conversation_id": None,
        "indexed_docs": [], "agent_mode": False, "use_streaming": True,
        "self_correct": False, "query_transform": False,
        "thumbs_down_msgid": None,
        "api_key_mode": "env",
        "user_provider_choice": "Groq",
        "user_provider_choice_display": "Groq (Free · Fast)",
        "user_groq_key": "", "user_gemini_key": "", "user_openrouter_key": "",
        "user_mistral_key": "", "user_openai_key": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_auth_page():
    col_left, col_right = st.columns([3, 2], gap="large")

    with col_left:
        st.markdown("""
        <div class="landing-eyebrow">
            <span class="edot"></span>
            Production-Ready · RAG v3 Engine
        </div>
        <h1 class="landing-h1">
            Your documents,<br/>
            <span class="grad">supercharged with AI.</span>
        </h1>
        <p class="landing-sub">
            Upload any document and ask questions in natural language.
            Get grounded, cited answers in milliseconds — powered by hybrid
            retrieval, neural reranking, and self-corrective reasoning.
        </p>
        <div style="margin-bottom:2rem;">
            <div class="lf-item">Hybrid vector + BM25 search</div>
            <div class="lf-item">Multi-provider: Groq · Gemini · OpenRouter · Mistral · OpenAI</div>
            <div class="lf-item">Streaming agent mode with web search</div>
            <div class="lf-item">Per-user knowledge bases + analytics</div>
        </div>
        """, unsafe_allow_html=True)

    with col_right:
        st.markdown("""
        <div class="vis-card">
            <div class="vis-card-top">
                <div class="vis-bot">⬡</div>
                <div class="vis-live"><div class="vldot"></div>SYSTEM LIVE</div>
            </div>
            <div class="vis-metric"><div class="vm-label">RESPONSE LATENCY</div><div class="vm-val">&lt; 1.2s typical</div></div>
            <div class="vis-metric"><div class="vm-label">RETRIEVAL QUALITY</div><div class="vm-val">Hybrid + Reranked</div></div>
            <div style="display:flex;flex-wrap:wrap;gap:.4rem;margin-top:.75rem;">
                <span class="hp hp-cyan">⬡ Neural RAG</span>
                <span class="hp hp-green">✓ Grounded</span>
                <span class="hp hp-violet">⚡ Streaming</span>
                <span class="hp hp-amber">⬡ Agent Mode</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="auth-surface">', unsafe_allow_html=True)
    auth = get_auth_manager()
    tab_login, tab_register = st.tabs(["🔐  Sign In", "✦  Create Account"])

    with tab_login:
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="your_username")
            password = st.text_input("Password", type="password", placeholder="••••••••")
            sub = st.form_submit_button("Sign In →", type="primary", use_container_width=True)
        if sub:
            if username and password:
                user = auth.authenticate_user(username, password)
                if user:
                    st.session_state.authenticated = True
                    st.session_state.user_id = user.id
                    st.session_state.username = user.username
                    st.rerun()
                else:
                    st.error("Invalid credentials.")
            else:
                st.warning("Please fill in both fields.")

    with tab_register:
        with st.form("reg_form"):
            ru = st.text_input("Username", placeholder="choose_username")
            re = st.text_input("Email", placeholder="you@example.com")
            rp = st.text_input("Password", type="password", placeholder="••••••••")
            rs = st.form_submit_button("Create Account →", type="primary", use_container_width=True)
        if rs:
            if ru and re and rp:
                try:
                    auth.create_user(ru, re, rp)
                    st.success(f"✅ Account created! Please sign in as **{ru}**.")
                except ValueError as e:
                    st.error(str(e))
            else:
                st.warning("Please fill in all fields.")
    st.markdown("</div>", unsafe_allow_html=True)


def render_sidebar():
    with st.sidebar:
        uname = st.session_state.username or "?"
        initial = uname[0].upper()
        st.markdown(f"""
        <div class="user-profile">
            <div class="user-avatar">{initial}</div>
            <div><div class="user-name">{uname}</div><div class="user-status">Active session</div></div>
        </div>""", unsafe_allow_html=True)

        if st.button("⏻  Logout", use_container_width=True):
            uid = st.session_state.get("user_id")
            if uid and uid in _PIPELINE_CACHE:
                del _PIPELINE_CACHE[uid]
            if uid:
                try:
                    from src.llm.multi_provider_client import clear_user_client
                    clear_user_client(uid)
                except Exception:
                    pass
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()

        st.divider()

        st.markdown('<div class="sb-label">Active Provider</div>', unsafe_allow_html=True)
        try:
            from src.llm.multi_provider_client import get_llm_client
            _llm = get_llm_client(user_id=st.session_state.get("user_id"))
            provider = _llm.get_active_provider()
            cls_map = {"groq": "pb-groq", "gemini": "pb-gemini", "openrouter": "pb-openrouter"}
            icon_map = {"groq": "⚡", "gemini": "◈", "openrouter": "⇄"}
            key_src = "🔑 Your Key" if _llm.using_user_keys() else "🔒 Built-in"
            st.markdown(
                f'<div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:.5rem;">' +
                f'<span class="pb {cls_map.get(provider, "pb-unknown")}">{icon_map.get(provider, "⬡")} {provider.upper()}</span>' +
                f'<span class="pb pb-unknown">{key_src}</span></div>',
                unsafe_allow_html=True,
            )
        except Exception:
            st.caption("Provider unavailable")

        st.divider()

        st.markdown('<div class="sb-label">⚙ API Settings</div>', unsafe_allow_html=True)

        _mode_labels = ["🔒 Built-in key", "🔑 My own key"]
        _mode_values = {"🔒 Built-in key": "env", "🔑 My own key": "user"}
        _cur_idx = 0 if st.session_state.api_key_mode == "env" else 1

        selected_label = st.selectbox(
            "Key Source", options=_mode_labels, index=_cur_idx,
            label_visibility="collapsed", key="sb_api_key_mode_sel",
        )
        st.session_state.api_key_mode = _mode_values[selected_label]

        if st.session_state.api_key_mode == "env":
            env_has = bool(
                settings.groq_api_key
                or os.environ.get("GEMINI_API_KEY")
                or os.environ.get("OPENROUTER_API_KEY")
            )
            if env_has:
                st.success("✅ App keys active from .env")
            else:
                st.error("⚠️ No keys in .env — switch to My own key")
        else:
            st.markdown('<div class="settings-panel">', unsafe_allow_html=True)
            st.markdown('<div class="settings-title">⚙ API Key Configuration</div>', unsafe_allow_html=True)

            _prov_options = ["Groq (Free · Fast)", "Gemini (Google AI)", "OpenRouter (Multi-model)", "Mistral AI", "OpenAI (GPT-4o)"]
            provider_choice = st.selectbox(
                "Provider", options=_prov_options,
                key="sb_provider_select",
                index=_prov_options.index(st.session_state.get("user_provider_choice_display", "Groq (Free · Fast)")),
            )
            st.session_state.user_provider_choice_display = provider_choice

            _prov_map = {
                "Groq (Free · Fast)": "Groq",
                "Gemini (Google AI)": "Gemini",
                "OpenRouter (Multi-model)": "OpenRouter",
                "Mistral AI": "Mistral",
                "OpenAI (GPT-4o)": "OpenAI",
            }
            _prov_key = _prov_map[provider_choice]
            st.session_state.user_provider_choice = _prov_key

            help_map = {
                "Groq":       ("GROQ_API_KEY", "gsk_…   console.groq.com (free)"),
                "Gemini":     ("GEMINI_API_KEY", "AIza… aistudio.google.com (free)"),
                "OpenRouter": ("OPENROUTER_API_KEY", "sk-or-… openrouter.ai"),
                "Mistral":    ("MISTRAL_API_KEY", "sk-… console.mistral.ai"),
                "OpenAI":     ("OPENAI_API_KEY", "sk-… platform.openai.com"),
            }
            env_var, placeholder = help_map.get(_prov_key, ("API_KEY", "paste your key here"))

            saved_keys = {
                "Groq": st.session_state.user_groq_key,
                "Gemini": st.session_state.user_gemini_key,
                "OpenRouter": st.session_state.user_openrouter_key,
                "Mistral": st.session_state.get("user_mistral_key", ""),
                "OpenAI": st.session_state.get("user_openai_key", ""),
            }

            key_input = st.text_input(
                env_var, type="password",
                value=saved_keys.get(_prov_key, ""),
                placeholder=placeholder,
                key=f"sb_keyinput_{_prov_key}",
            )

            c_save, c_clear = st.columns(2)
            with c_save:
                if st.button("💾 Save & Activate", type="primary", use_container_width=True, key="sb_btn_save"):
                    if not key_input.strip():
                        st.warning("Paste your key first.")
                    else:
                        _store_key(_prov_key, key_input.strip())
                        _activate_provider(_prov_key)
            with c_clear:
                if st.button("✕ Clear All", use_container_width=True, key="sb_btn_clear"):
                    _clear_all_keys()

            _key_pills = []
            if st.session_state.user_groq_key:
                _key_pills.append('<span class="pb pb-groq">⚡ Groq ✓</span>')
            if st.session_state.user_gemini_key:
                _key_pills.append('<span class="pb pb-gemini">◈ Gemini ✓</span>')
            if st.session_state.user_openrouter_key:
                _key_pills.append('<span class="pb pb-openrouter">⇄ OpenRouter ✓</span>')
            if st.session_state.get("user_mistral_key"):
                _key_pills.append('<span class="pb pb-groq">◆ Mistral ✓</span>')
            if st.session_state.get("user_openai_key"):
                _key_pills.append('<span class="pb pb-gemini">◎ OpenAI ✓</span>')
            if _key_pills:
                st.markdown(f'<div style="display:flex;flex-wrap:wrap;gap:4px;margin-top:.5rem;">{"".join(_key_pills)}</div>', unsafe_allow_html=True)
            else:
                st.warning("⚠ No key saved yet.")
            st.markdown("</div>", unsafe_allow_html=True)

        st.divider()

        st.markdown('<div class="sb-label">Pipeline Settings</div>', unsafe_allow_html=True)
        st.session_state.use_streaming   = st.toggle("⚡ Streaming",      value=st.session_state.use_streaming)
        st.session_state.agent_mode      = st.toggle("⬡ Agent Mode",      value=st.session_state.agent_mode)
        st.session_state.self_correct    = st.toggle("⟳ Self-Correction", value=st.session_state.self_correct)
        st.session_state.query_transform = st.toggle("⇄ Multi-Query",     value=st.session_state.query_transform)

        st.divider()

        st.markdown('<div class="sb-label">Knowledge Base</div>', unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "files", type=settings.allowed_extensions,
            accept_multiple_files=True, label_visibility="collapsed",
        )
        if uploaded_files:
            if st.button("⬆  Index Documents", type="primary", use_container_width=True):
                handle_upload(uploaded_files)

        if st.session_state.indexed_docs:
            for doc in st.session_state.indexed_docs:
                icon = "✓" if doc.status == DocumentStatus.INDEXED else "✗"
                q = getattr(doc, "quality_score", None)
                q_str = f" · Q:{q:.0%}" if q else ""
                color = "var(--neon-green)" if doc.status == DocumentStatus.INDEXED else "#ff5050"
                st.markdown(
                    f'<div class="doc-item"><span style="color:{color};font-size:.9rem;font-weight:700;">{icon}</span>' +
                    f'<div><div class="doc-name">{doc.filename}</div><div class="doc-meta">{doc.chunk_count} chunks{q_str}</div></div></div>',
                    unsafe_allow_html=True,
                )

        st.divider()
        render_kb_stats()

        st.divider()
        if st.button("✕  Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.conversation_id = None
            st.session_state.thumbs_down_msgid = None
            st.rerun()


def _store_key(provider: str, key: str):
    if provider == "Groq":        st.session_state.user_groq_key = key
    elif provider == "Gemini":    st.session_state.user_gemini_key = key
    elif provider == "OpenRouter":st.session_state.user_openrouter_key = key
    elif provider == "Mistral":
        st.session_state.user_mistral_key = key
        os.environ["MISTRAL_API_KEY"] = key
    elif provider == "OpenAI":
        st.session_state.user_openai_key = key
        os.environ["OPENAI_API_KEY"] = key


def _activate_provider(provider: str):
    try:
        from src.llm.multi_provider_client import get_llm_client
        get_llm_client(
            user_id=st.session_state.get("user_id"),
            groq_api_key=st.session_state.user_groq_key or None,
            gemini_api_key=st.session_state.user_gemini_key or None,
            openrouter_api_key=st.session_state.user_openrouter_key or None,
        )
        st.success(f"✅ {provider} key activated!")
    except Exception as e:
        st.error(f"Failed: {e}")
    st.rerun()


def _clear_all_keys():
    st.session_state.user_groq_key = ""
    st.session_state.user_gemini_key = ""
    st.session_state.user_openrouter_key = ""
    st.session_state.user_mistral_key = ""
    st.session_state.user_openai_key = ""
    try:
        from src.llm.multi_provider_client import clear_user_client
        clear_user_client(st.session_state.get("user_id", ""))
    except Exception:
        pass
    st.rerun()


def handle_upload(uploaded_files):
    pipeline = get_pipeline()
    upload_path = settings.upload_path
    with st.spinner("Indexing documents…"):
        for uf in uploaded_files:
            if uf.size > settings.max_file_size_bytes:
                st.sidebar.error(f"✗ '{uf.name}' exceeds {settings.max_file_size_mb}MB.")
                continue
            dest = upload_path / uf.name
            dest.write_bytes(uf.getbuffer())
            quality_score = None
            try:
                from src.extraction.quality_extractor import QualityExtractor
                qr = QualityExtractor().extract(dest)
                quality_score = qr.quality_score
                if not qr.is_acceptable:
                    st.sidebar.warning(f"⚠ **{uf.name}** low quality ({quality_score:.0%}): " + ", ".join(qr.issues[:2]))
            except Exception:
                pass
            result = pipeline.ingest_document(dest, user_id=st.session_state.user_id)
            if quality_score is not None:
                result.__dict__["quality_score"] = quality_score
            st.session_state.indexed_docs.append(result)
            if result.status == DocumentStatus.INDEXED:
                q_info = f" · quality {quality_score:.0%}" if quality_score else ""
                st.sidebar.success(f"✓ **{uf.name}** — {result.chunk_count} chunks{q_info}")
            else:
                st.sidebar.error(f"✗ {uf.name}: {result.message}")


def render_kb_stats():
    pipeline = get_pipeline()
    try:
        stats = pipeline.get_kb_stats(user_id=st.session_state.user_id)
        c1, c2 = st.columns(2)
        c1.metric("Documents", stats["total_docs"])
        c2.metric("Chunks", stats["total_chunks"])
    except Exception:
        st.caption("Stats unavailable")


def render_main():
    pills = ""
    pills += '<span class="hp hp-cyan">⇄ Hybrid</span>'
    pills += '<span class="hp hp-green">⬡ Reranking</span>'
    if st.session_state.use_streaming:   pills += '<span class="hp hp-violet">⚡ Streaming</span>'
    if st.session_state.agent_mode:      pills += '<span class="hp hp-amber">⬡ Agent</span>'
    if st.session_state.self_correct:    pills += '<span class="hp hp-green">⟳ Self-Correct</span>'
    if st.session_state.query_transform: pills += '<span class="hp hp-blue">⇄ Multi-Query</span>'

    st.markdown(f"""
    <div class="hud-header">
        <div class="hud-brand">
            <div class="hud-logo">⬡</div>
            <div>
                <div class="hud-title">NeuralRAG</div>
                <div class="hud-version">v3.0 · Knowledge Engine</div>
            </div>
        </div>
        <div class="hud-pills">{pills}</div>
    </div>
    """, unsafe_allow_html=True)

    tab_chat, tab_analytics, tab_eval, tab_routing = st.tabs([
        "◈  Chat", "⬡  Analytics", "⟳  Evaluation", "⇄  Routing & Health",
    ])
    with tab_chat:      render_chat_tab()
    with tab_analytics: render_analytics_tab()
    with tab_eval:      render_eval_tab()
    with tab_routing:   render_routing_tab()


def render_chat_tab():
    if not st.session_state.messages:
        st.markdown("""
        <div style="text-align:center;padding:3rem 1rem;color:var(--text-dim);">
            <div style="font-size:2.5rem;margin-bottom:1rem;">⬡</div>
            <div style="font-family:'Syne',sans-serif;font-size:1.1rem;font-weight:700;color:var(--text-muted);margin-bottom:.5rem;">Ready to search your knowledge base</div>
            <div style="font-size:.85rem;max-width:28rem;margin:0 auto;line-height:1.6;">Upload documents in the sidebar, then ask questions here. Enable <strong style="color:var(--neon-amber);">Agent Mode</strong> for web search + multi-step reasoning.</div>
        </div>""", unsafe_allow_html=True)

    for msg in st.session_state.messages:
        role = msg["role"]
        avatar = "🧑" if role == "user" else "⬡"
        with st.chat_message("user" if role == "user" else "assistant", avatar=avatar):
            st.markdown(msg["content"])
            if role == "assistant":
                conf = msg.get("confidence")
                corr = msg.get("correction_applied", "none")
                if conf is not None:
                    level = "high" if conf >= 0.55 else "medium" if conf >= 0.30 else "low"
                    badge = f'<span class="conf-badge cb-{level}">◈ conf: {conf:.2f}</span>'
                    if corr and corr != "none":
                        badge += f' <span class="conf-badge cb-medium">⟳ {corr}</span>'
                    st.markdown(badge, unsafe_allow_html=True)

                sources = msg.get("sources", [])
                if sources:
                    source_meta = []
                    msg_id = msg.get("msg_id", "")
                    for i, src in enumerate(sources, 1):
                        meta = src.metadata if hasattr(src, "metadata") else {}
                        fname = meta.get("source") or meta.get("filename") or meta.get("title") or (src.doc_id if hasattr(src, "doc_id") else f"Document {i}")
                        score = src.similarity_score if hasattr(src, "similarity_score") else 0.0
                        reranked = meta.get("reranked", False)
                        method = meta.get("retrieval_method", "vector")
                        preview = (src.content[:300] if hasattr(src, "content") else "").replace("\n", " ").strip()
                        page = meta.get("page") or meta.get("page_number")
                        chunk_id = meta.get("chunk_id") or (src.doc_id if hasattr(src, "doc_id") else None)
                        url = meta.get("url") or meta.get("link") or meta.get("source_url") or meta.get("web_url")
                        source_meta.append(dict(i=i, fname=fname, score=score, reranked=reranked, method=method, preview=preview, page=page, chunk_id=chunk_id, url=url))

                    chips = '<div style="display:flex;flex-wrap:wrap;gap:4px;margin:8px 0 4px;">'
                    for s in source_meta:
                        safe = s["fname"].replace('"','').replace("'","")
                        pg = f' · p.{s["page"]}' if s["page"] is not None else ""
                        if s["url"]:
                            chips += f'<a href="{s["url"]}" target="_blank" class="cite-chip cc-web">⇗ Source {s["i"]}</a>'
                        else:
                            chips += f'<span class="cite-chip cc-kb" title="{safe}{pg}">⬡ {s["fname"][:20]}{"…" if len(s["fname"])>20 else ""}{pg}</span>'
                    chips += "</div>"
                    st.markdown(chips, unsafe_allow_html=True)

                    with st.expander(f"◈ {len(sources)} source(s) — expand", expanded=False):
                        for s in source_meta:
                            pct = int(min(s["score"] * 100, 100))
                            score = s["score"]
                            rerank_tag = ' <span class="hp hp-green" style="font-size:.62rem;">✓ reranked</span>' if s["reranked"] else ""
                            method_tag = f' <span class="hp hp-cyan" style="font-size:.62rem;">{s["method"]}</span>'
                            page_tag = f' <span class="hp hp-amber" style="font-size:.62rem;">p.{s["page"]}</span>' if s["page"] is not None else ""
                            if s["url"]:
                                link_html = f'<a href="{s["url"]}" target="_blank" rel="noopener noreferrer" class="cite-chip cc-web" style="margin-top:8px;display:inline-flex;">⇗ Open source</a>'
                            else:
                                chunk_str = f' · chunk {s["chunk_id"]}' if s["chunk_id"] else ""
                                link_html = f'<div style="margin-top:8px;font-family:monospace;font-size:.72rem;color:var(--text-dim);">◈ {s["fname"]}{chunk_str}</div>'
                            st.markdown(
                                f'<div class="src-card"><div class="src-title">Source {s["i"]}: {s["fname"]}{rerank_tag}{method_tag}{page_tag}</div><div class="src-bar-wrap"><span style="font-size:.65rem;color:var(--text-dim);">REL</span><div class="src-bar-bg"><div class="src-bar-fill" style="width:{pct}%"></div></div><span class="src-score">{score:.3f}</span></div><div class="src-preview">{s["preview"]}…</div>{link_html}</div>',
                                unsafe_allow_html=True,
                            )

                agent_steps = msg.get("agent_steps", [])
                if agent_steps:
                    with st.expander(f"⬡ Agent reasoning — {len(agent_steps)} step(s)", expanded=False):
                        for step in agent_steps:
                            st.markdown(f"**Step {step['iteration']}** → `{step['tool']}` with `{step.get('args', {})}`\n\n> {step.get('observation', '')[:300]}")

                lat = msg.get("latency_ms")
                msg_id = msg.get("msg_id", "")
                rated = msg.get("feedback")
                fcol1, fcol2, fcol3 = st.columns([1, 1, 10])
                with fcol1:
                    if rated is None:
                        if st.button("▲", key=f"up_{msg_id}", help="Good answer"):
                            _record_feedback(msg, 1); st.rerun()
                    elif rated == 1:
                        st.caption("▲")
                with fcol2:
                    if rated is None:
                        if st.button("▼", key=f"dn_{msg_id}", help="Poor answer"):
                            st.session_state.thumbs_down_msgid = msg_id; st.rerun()
                    elif rated == -1:
                        st.caption("▼")
                with fcol3:
                    parts = []
                    if lat: parts.append(f"⏱ {lat:.0f}ms")
                    if msg.get("failure_type"): parts.append(f"✗ {msg['failure_type']}")
                    if parts: st.caption(" · ".join(parts))

    if st.session_state.thumbs_down_msgid:
        render_feedback_dialog(st.session_state.thumbs_down_msgid)

    st.markdown("---")
    with st.form("chat_form", clear_on_submit=True):
        placeholder = "Ask anything — agent will search docs + web!" if st.session_state.agent_mode else "Ask a question about your documents…"
        col_input, col_btn = st.columns([6, 1])
        with col_input:
            user_input = st.text_input("Message", placeholder=placeholder, label_visibility="collapsed")
        with col_btn:
            submitted = st.form_submit_button("Send →", type="primary", use_container_width=True)
    if submitted and user_input.strip():
        handle_chat(user_input.strip()); st.rerun()


def render_feedback_dialog(msg_id: str):
    st.markdown('<div class="fb-surface">', unsafe_allow_html=True)
    st.markdown("#### ▼ What went wrong?")
    FAILURE_OPTIONS = {
        "Hallucination": "hallucination", "Retrieval Gap": "retrieval_gap",
        "Partial Answer": "partial_answer", "Missing Citation": "citation_missing",
        "Off-Topic": "off_topic", "Wrong Format": "wrong_format", "Other": "other",
    }
    col_type, col_text = st.columns([2, 3])
    with col_type:
        failure_label = st.selectbox("Failure type", list(FAILURE_OPTIONS.keys()), key="fb_sel")
    with col_text:
        correction = st.text_input("Correct answer (optional)", placeholder="What should it have said?", key="fb_correction")
    col_sub, col_skip = st.columns([1, 1])
    with col_sub:
        if st.button("✓ Submit Feedback", type="primary", use_container_width=True):
            for msg in st.session_state.messages:
                if msg.get("msg_id") == msg_id:
                    _record_structured_feedback(msg, failure_type=FAILURE_OPTIONS[failure_label], expected=correction.strip() if correction.strip() else None)
                    break
            st.session_state.thumbs_down_msgid = None
            st.success("Feedback recorded."); st.rerun()
    with col_skip:
        if st.button("Skip", use_container_width=True):
            for msg in st.session_state.messages:
                if msg.get("msg_id") == msg_id:
                    _record_feedback(msg, -1); break
            st.session_state.thumbs_down_msgid = None; st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


def _record_feedback(msg: dict, rating: int):
    try:
        get_pipeline().record_feedback(
            user_id=st.session_state.user_id, query=msg.get("query", ""),
            answer=msg.get("content", ""), rating=rating,
            conversation_id=st.session_state.conversation_id, latency_ms=msg.get("latency_ms"),
        )
        msg["feedback"] = rating
    except Exception as e:
        logger.warning(f"Feedback error: {e}")


def _record_structured_feedback(msg: dict, failure_type: str, expected: str = None):
    try:
        from src.feedback.structured_feedback import StructuredFeedbackCollector, FailureType
        from src.prioritization.priority_framework import get_priority_framework
        collector = StructuredFeedbackCollector()
        ft = FailureType(failure_type)
        collector.record(
            user_id=st.session_state.user_id, query=msg.get("query", ""),
            answer=msg.get("content", ""), rating=-1, failure_type=ft,
            expected_response=expected,
            retrieved_doc_names=[s.metadata.get("source", s.doc_id) for s in msg.get("sources", []) if hasattr(s, "metadata")],
            retrieval_scores=[s.similarity_score for s in msg.get("sources", []) if hasattr(s, "similarity_score")],
            confidence_scores={"retrieval": msg.get("confidence", 0.0)} if msg.get("confidence") else {},
            latency_ms=msg.get("latency_ms"),
        )
        get_priority_framework().record_query_failure(query=msg.get("query", ""), failure_type=failure_type, user_id=st.session_state.user_id)
        msg["feedback"] = -1
        msg["failure_type"] = failure_type
    except Exception as e:
        logger.warning(f"Structured feedback error: {e}")
        _record_feedback(msg, -1)


def handle_chat(query: str):
    pipeline = get_pipeline()
    user_id = st.session_state.user_id
    msg_id = str(uuid.uuid4())[:8]
    st.session_state.messages.append({"role": "user", "content": query, "msg_id": msg_id + "_u", "query": query})

    if st.session_state.agent_mode:
        try:
            from src.agents.rag_agent import RAGAgent
            stats = pipeline.get_kb_stats(user_id=user_id)
            has_docs = stats.get("total_chunks", 0) > 0
            agent = RAGAgent(pipeline=pipeline, user_id=user_id, has_docs=has_docs)
            with st.spinner("⬡ Agent reasoning…"):
                result = agent.run(query)
            answer = result["answer"]; agent_steps = result["steps"]
        except Exception as exc:
            answer = f"Agent error: {exc}"; agent_steps = []
        st.session_state.messages.append({"role": "assistant", "content": answer, "agent_steps": agent_steps, "msg_id": msg_id, "query": query})
        return

    try:
        total_chunks = pipeline.get_kb_stats(user_id=user_id).get("total_chunks", 0)
    except Exception:
        total_chunks = 0
    if total_chunks == 0:
        st.session_state.messages.pop()
        st.warning("⚠ No documents in knowledge base. Upload a document first.")
        return

    if st.session_state.self_correct:
        try:
            from src.self_correct.reflective_rag import CorrectiveRAG
            corrective = CorrectiveRAG(pipeline=pipeline)
            with st.spinner("⟳ Checking retrieval confidence…"):
                result = corrective.chat_with_correction(query, user_id=user_id)
            confidence = result["confidence"].overall
            st.session_state.messages.append({"role": "assistant", "content": result["answer"], "sources": result.get("sources", []), "confidence": confidence, "correction_applied": result.get("correction_applied", "none"), "latency_ms": result.get("latency_ms"), "msg_id": msg_id, "query": query})
            return
        except Exception as exc:
            logger.warning(f"Self-correct failed: {exc}")

    if st.session_state.query_transform:
        try:
            from src.query_transform.transformer import QueryTransformer
            transformer = QueryTransformer()
            variants = transformer.transform(query, strategy="multi_query", n=3)
            retriever = pipeline._get_retriever(user_id)
            all_chunks = []
            for v in variants:
                r = retriever.retrieve(query=v, top_k=4)
                all_chunks.extend(r.chunks)
            deduped = transformer.deduplicate_results(all_chunks)[:5]
            from src.utils.models import RetrievalResult
            merged = RetrievalResult(query=query, chunks=deduped)
            optimized = pipeline._optimizer.optimize(merged, query=query)
            context = pipeline._optimizer.to_context_string(optimized)
            llm_res = pipeline.llm.generate(query=query, context=context)
            st.session_state.messages.append({"role": "assistant", "content": llm_res["answer"], "sources": deduped, "latency_ms": None, "msg_id": msg_id, "query": query})
            return
        except Exception as exc:
            logger.warning(f"Query transform failed: {exc}")

    if st.session_state.use_streaming:
        with st.chat_message("assistant", avatar="⬡"):
            placeholder = st.empty()
            full_answer = ""
            t0 = time.perf_counter()
            for token in pipeline.chat_stream(query=query, user_id=user_id, conversation_id=st.session_state.conversation_id):
                full_answer += token
                placeholder.markdown(full_answer + "▌")
            placeholder.markdown(full_answer)
            latency_ms = (time.perf_counter() - t0) * 1000
            st.caption(f"⏱ {latency_ms:.0f}ms · ⚡ streamed")
        st.session_state.messages.append({"role": "assistant", "content": full_answer, "latency_ms": latency_ms, "msg_id": msg_id, "query": query})
        st.session_state.conversation_id = st.session_state.conversation_id or str(uuid.uuid4())
    else:
        with st.spinner("⬡ Thinking…"):
            response = pipeline.chat(ChatRequest(query=query, conversation_id=st.session_state.conversation_id), user_id=user_id)
        st.session_state.conversation_id = response.conversation_id
        st.session_state.messages.append({"role": "assistant", "content": response.answer, "sources": response.sources, "latency_ms": response.latency_ms, "msg_id": msg_id, "query": query})


def render_analytics_tab():
    pipeline = get_pipeline()
    st.markdown("### ⬡ Pipeline Performance")
    try:
        metrics = pipeline.get_metrics_summary()
        feedback = pipeline.get_feedback_summary(user_id=st.session_state.user_id)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Queries", metrics["total_queries"])
        c2.metric("Avg Latency",   f"{metrics['avg_latency_ms']:.0f} ms")
        c3.metric("P95 Latency",   f"{metrics['p95_latency_ms']:.0f} ms")
        c4.metric("Error Rate",    f"{metrics['error_rate']:.1f}%")
        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Total Tokens",  metrics["total_tokens"])
        c6.metric("Avg Tokens",    f"{metrics['avg_tokens']:.0f}")
        c7.metric("Satisfaction",  f"{feedback.get('satisfaction_rate', 0):.0f}%")
        c8.metric("Prometheus",    "✓ ON" if metrics["prometheus_enabled"] else "✗ OFF")
    except Exception as e:
        st.warning(f"Metrics unavailable: {e}")

    st.divider()
    st.markdown("### ◈ Failure Analysis")
    try:
        from src.feedback.structured_feedback import get_structured_feedback
        analysis = get_structured_feedback().get_failure_analysis(user_id=st.session_state.user_id)
        if analysis["total"] == 0:
            st.info("No feedback yet. Click ▼ on any answer to track failures.")
        else:
            a1, a2, a3 = st.columns(3)
            a1.metric("Total Feedback", analysis["total"])
            a2.metric("Positive ▲",    analysis["positive"])
            a3.metric("Negative ▼",    analysis["negative"])
            if analysis.get("top_issues"):
                st.markdown("**Top Failure Types:**")
                for issue_type, count in analysis["top_issues"]:
                    pct = round(count / max(analysis["negative"], 1) * 100)
                    st.progress(pct / 100, text=f"`{issue_type}` — {count}x ({pct}%)")
            if analysis.get("recommended_fixes"):
                st.markdown("**Recommended Fixes:**")
                for fix in analysis["recommended_fixes"][:3]:
                    st.markdown(f'<div style="background:rgba(0,255,163,0.05);border:1px solid rgba(0,255,163,0.15);border-radius:10px;padding:10px 14px;margin:4px 0;font-size:.84rem;"><strong style="color:var(--neon-green);">{fix["label"]}</strong> ({fix["count"]}x)<br><span style="color:var(--text-dim);">⬡ {fix["fix"]}</span></div>', unsafe_allow_html=True)
    except Exception as e:
        st.info(f"Structured feedback: {e}")

    st.divider()
    st.markdown("### ◆ Priority Action Plan")
    try:
        from src.prioritization.priority_framework import get_priority_framework
        actions = get_priority_framework().get_action_plan(top_n=5)
        if not actions:
            st.info("No failures recorded yet.")
        else:
            for a in actions:
                urgency_cls = {"immediate": "immediate", "this_week": "this_week", "this_month": "this_month"}.get(a.urgency, "")
                emoji = {"immediate": "●", "this_week": "◆", "this_month": "○"}.get(a.urgency, "◈")
                st.markdown(f'<div class="action-item {urgency_cls}"><div class="action-rank">#{a.rank} {emoji} {a.urgency.upper()} · score: {a.priority_score:.1f}</div><div class="action-issue">{a.issue}</div><div class="action-fix">⬡ {a.suggested_fix}</div></div>', unsafe_allow_html=True)
    except Exception as e:
        st.info(f"Priority framework: {e}")

    st.divider()
    st.markdown("### ▼ Recent Low-Rated Queries")
    try:
        feedback = pipeline.get_feedback_summary(user_id=st.session_state.user_id)
        bad = feedback.get("bad_queries", [])
        if bad:
            for bq in bad[:8]:
                comment = f'<br><span style="color:var(--text-dim);font-style:italic">{bq["comment"]}</span>' if bq.get("comment") else ""
                st.markdown(f'<div style="padding:8px 12px;background:rgba(255,80,80,0.04);border-left:3px solid rgba(255,80,80,0.4);border-radius:0 8px 8px 0;margin:4px 0;font-size:.82rem;color:var(--text-muted);"><code style="color:var(--text-primary);">{bq["query"]}</code>{comment}</div>', unsafe_allow_html=True)
        else:
            st.info("No negative feedback yet.")
    except Exception:
        st.info("Feedback data unavailable.")


def render_eval_tab():
    st.markdown("### ⟳ Automated Evaluation Suite")
    st.markdown('<div style="font-size:.88rem;color:var(--text-muted);margin-bottom:1rem;">Run the built-in 50-query test suite. Scores: <strong>Retrieval Precision</strong>, <strong>Answer Correctness (F1)</strong>, <strong>Groundedness</strong>.</div>', unsafe_allow_html=True)
    ca, cb, cc = st.columns(3)
    eval_cat = ca.selectbox("Category", ["all", "factual", "reasoning", "summary", "comparison", "multi-hop"])
    eval_pri = cb.selectbox("Priority",  ["all", "high", "medium", "low"])
    max_q    = cc.number_input("Max queries", min_value=1, max_value=50, value=10)
    if st.button("▶ Run Evaluation", type="primary"):
        try:
            from src.evaluation.eval_pipeline import EvaluationPipeline
            from src.evaluation.eval_dataset import load_eval_dataset
            queries = load_eval_dataset(category=None if eval_cat == "all" else eval_cat, priority=None if eval_pri == "all" else eval_pri, max_queries=int(max_q))
            if not queries:
                st.warning("No queries match those filters."); return
            progress  = st.progress(0, text="Starting evaluation…")
            evaluator = EvaluationPipeline(get_pipeline())
            results = []
            for i, q in enumerate(queries):
                progress.progress((i + 1) / len(queries), text=f"Running {q.query_id} ({i+1}/{len(queries)})…")
                results.append(evaluator._evaluate_one(q))
            progress.empty()
            n = len(results); valid = [r for r in results if r.error is None]; passed = [r for r in valid if r.passed]
            def avg(v): return round(sum(v) / len(v), 3) if v else 0.0
            s1, s2, s3, s4, s5 = st.columns(5)
            s1.metric("Pass Rate",    f"{round(len(passed)/max(n,1)*100,1)}%", delta=f"{len(passed)}/{n}")
            s2.metric("Retrieval",    avg([r.retrieval_precision for r in valid]))
            s3.metric("Correctness",  avg([r.answer_correctness for r in valid]))
            s4.metric("Groundedness", avg([r.groundedness for r in valid]))
            s5.metric("Avg Latency",  f"{avg([r.latency_ms for r in valid]):.0f}ms")
            st.divider()
            for r in results:
                cols = st.columns([2, 5, 1, 1, 1, 1, 1])
                cols[0].caption(r.query_id); cols[1].caption(r.query[:55] + ("…" if len(r.query) > 55 else ""))
                cols[2].caption(f"{r.retrieval_precision:.2f}"); cols[3].caption(f"{r.answer_correctness:.2f}")
                cols[4].caption(f"{r.groundedness:.2f}"); cols[5].caption(f"{r.overall_score:.2f}")
                cols[6].caption("✗ ERR" if r.error else ("✓" if r.passed else "✗"))
        except Exception as e:
            st.error(f"Evaluation error: {e}")
            import traceback; st.code(traceback.format_exc())


def render_routing_tab():
    st.markdown("### ⇄ LLM Provider Health")
    try:
        from src.routing.smart_router import get_smart_router, RoutingStrategy
        router = get_smart_router(); status = router.get_status()
        for pname, s in status.items():
            dot = "dot-ok" if s["status"] == "CLOSED" else "dot-err"
            slbl = "HEALTHY" if s["status"] == "CLOSED" else "CIRCUIT OPEN"
            st.markdown(
                f'<div class="prov-row"><div style="display:flex;align-items:center;"><span class="{dot}"></span><span class="prov-name">{pname.upper()}</span>&nbsp;<span class="hp {"hp-green" if s["status"]=="CLOSED" else "hp-amber"}" style="font-size:.65rem;">{slbl}</span></div><div style="display:flex;gap:18px;flex-wrap:wrap;"><span class="prov-stat">⏱ {s["avg_latency_ms"]:.0f}ms</span><span class="prov-stat">✓ {s["success_count"]}</span><span class="prov-stat">✗ {s["total_errors"]}</span><span class="prov-stat">{s["error_rate"]:.1f}% err</span><span class="prov-stat">pri:{s["priority"]}</span></div></div>',
                unsafe_allow_html=True,
            )
        col_prov, col_btn, col_all = st.columns([3, 2, 2])
        with col_prov: reset_target = st.selectbox("Provider", list(status.keys()), key="reset_sel")
        with col_btn:
            if st.button("⟳ Reset Selected", use_container_width=True):
                router.reset_circuit(reset_target); st.success(f"Reset: {reset_target}"); st.rerun()
        with col_all:
            if st.button("⟳ Reset All", use_container_width=True):
                router.reset_all_circuits(); st.success("All reset"); st.rerun()
        st.divider()
        strategy_map = {
            "Priority (best first)": RoutingStrategy.PRIORITY,
            "Cost-Aware (cheapest first)": RoutingStrategy.COST_AWARE,
            "Load Balance (round-robin)": RoutingStrategy.LOAD_BALANCE,
            "Fastest (by latency)": RoutingStrategy.FASTEST,
        }
        chosen = st.selectbox("Strategy", list(strategy_map.keys()))
        test_q = st.text_input("Test query", value="What is retrieval augmented generation?")
        if st.button("▶ Test Route", type="primary"):
            with st.spinner(f"Routing via {chosen}…"):
                try:
                    result = router.route(messages=[{"role": "user", "content": test_q}], strategy=strategy_map[chosen], max_tokens=200)
                    st.success(f"✓ **{result.get('provider','?').upper()}** in **{result.get('latency_ms', 0):.0f}ms** ({result.get('tokens_used', 0)} tokens)")
                    st.markdown(result["answer"][:500])
                except Exception as e:
                    st.error(f"Routing failed: {e}")
    except Exception as e:
        st.info(f"Smart router not available: {e}")

    st.divider()
    st.markdown("### ⬡ Tenant Isolation")
    try:
        from src.tenant.isolation import get_tenant_manager, IsolationLevel
        tm = get_tenant_manager(); tenants = tm.list_tenants()
        if tenants:
            for t in tenants:
                lvl_cls = {"high": "hp-green", "medium": "hp-blue", "low": "hp-cyan"}.get(t["isolation_level"], "hp-cyan")
                st.markdown(f'<div class="prov-row"><span class="prov-name">{t["tenant_id"]}</span><div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;"><span class="hp {lvl_cls}">{t["isolation_level"].upper()}</span><span class="prov-stat">{t["plan"]}</span><span class="prov-stat">{t["doc_count"]} docs · {t["query_count"]} queries</span><span class="prov-stat">{", ".join(t["compliance"])}</span></div></div>', unsafe_allow_html=True)
        else:
            st.info("Current user: MEDIUM isolation (separate ChromaDB collection).")
        with st.expander("+ Register Tenant"):
            ct1, ct2, ct3 = st.columns(3)
            new_tid  = ct1.text_input("Tenant ID")
            new_lv   = ct2.selectbox("Isolation Level", ["medium", "high", "low"])
            new_plan = ct3.selectbox("Plan", ["standard", "premium", "enterprise"])
            if st.button("Register", type="primary"):
                if new_tid:
                    tm.register_tenant(new_tid, IsolationLevel(new_lv), plan=new_plan)
                    st.success(f"✓ Registered: {new_tid}"); st.rerun()
    except Exception as e:
        st.info(f"Tenant manager: {e}")


def main():
    init_state()
    render_sidebar()
    render_main()


if __name__ == "__main__":
    main()
