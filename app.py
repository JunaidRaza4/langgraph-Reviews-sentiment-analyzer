import csv
import io
import os
from datetime import datetime
from typing import Literal, TypedDict

import streamlit as st
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

st.set_page_config(
    page_title="PulseGraph AI — Sentiment Studio",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .main .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }

        .studio-header {
            background: radial-gradient(circle at top right, rgba(20, 184, 166, 0.22), transparent 45%),
                        linear-gradient(135deg, #090d16 0%, #111827 55%, #132a38 100%);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 20px;
            padding: 1.6rem 2rem;
            margin-bottom: 1.4rem;
            box-shadow: 0 18px 40px -18px rgba(2, 6, 23, 0.65);
        }

        .studio-pill {
            display: inline-block;
            background: rgba(20, 184, 166, 0.14);
            color: #5eead4;
            border: 1px solid rgba(94, 234, 212, 0.28);
            padding: 0.22rem 0.7rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            margin-bottom: 0.55rem;
        }

        .studio-header h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 800;
            color: #f8fafc;
            letter-spacing: -0.02em;
        }

        .studio-header p {
            margin: 0.4rem 0 0 0;
            color: #94a3b8;
            font-size: 0.96rem;
        }

        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 1rem 1.2rem;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.04);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }

        .kpi-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.07);
        }

        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748b;
            margin-bottom: 0.35rem;
        }

        .kpi-value {
            font-size: 1.65rem;
            font-weight: 800;
            color: #0f172a;
            line-height: 1.1;
        }

        .panel-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 18px;
            padding: 1.35rem 1.5rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.04);
        }

        .panel-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0 0 0.85rem 0;
        }

        .badge-pos {
            background: #dcfce7;
            color: #15803d;
            border: 1px solid #86efac;
            padding: 0.28rem 0.8rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
        }

        .badge-neg {
            background: #fee2e2;
            color: #b91c1c;
            border: 1px solid #fca5a5;
            padding: 0.28rem 0.8rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
        }

        .badge-neu {
            background: #fef3c7;
            color: #b45309;
            border: 1px solid #fcd34d;
            padding: 0.28rem 0.8rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
        }

        .reason-box {
            background: #f8fafc;
            border-left: 4px solid #0f766e;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            color: #1e293b;
            font-size: 0.94rem;
            line-height: 1.5;
            margin: 0.75rem 0 1rem 0;
        }

        .dist-bar {
            display: flex;
            height: 12px;
            width: 100%;
            border-radius: 999px;
            overflow: hidden;
            background: #e2e8f0;
            margin-top: 0.45rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


class SentimentSchema(BaseModel):
    sentiment: Literal["Positive", "Negative", "Neutral"] = Field(
        description="Overall sentiment classification of the review."
    )
    confidence: int = Field(
        ge=0,
        le=100,
        description="Confidence score from 0 to 100.",
    )
    tone: str = Field(
        description="Short 1-2 word tone tag, e.g., Mixed, Appreciative, Frustrated, Balanced."
    )
    reason: str = Field(
        description="Concise 1-2 sentence explanation of why this sentiment fits."
    )


class ReviewState(TypedDict):
    review: str
    sentiment: str
    confidence: int
    tone: str
    reason: str


def get_api_key() -> str:
    try:
        if "GOOGLE_API_KEY" in st.secrets:
            return str(st.secrets["GOOGLE_API_KEY"]).strip()
    except Exception:
        pass
    return os.getenv("GOOGLE_API_KEY", "").strip()


@st.cache_resource
def build_workflow(api_key: str, model_name: str):
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0.1,
    )
    structured_llm = llm.with_structured_output(SentimentSchema)

    def analyze_review(state: ReviewState) -> dict:
        messages = [
            SystemMessage(
                content=(
                    "You are a precise review sentiment analyzer. "
                    "Understand English, Roman Urdu, and Hindi reviews accurately. "
                    "If a review has both praise and criticism, classify based on the dominant overall impression or Neutral if evenly split."
                )
            ),
            HumanMessage(content=f"Analyze this review:\n{state['review']}"),
        ]
        res: SentimentSchema = structured_llm.invoke(messages)
        return {
            "sentiment": res.sentiment,
            "confidence": res.confidence,
            "tone": res.tone,
            "reason": res.reason,
        }

    graph = StateGraph(ReviewState)
    graph.add_node("analyze_review", analyze_review)
    graph.add_edge(START, "analyze_review")
    graph.add_edge("analyze_review", END)
    return graph.compile()


def build_csv(records: list[dict]) -> str:
    output = io.StringIO()
    writer = csv.DictWriter(
        output, fieldnames=["time", "sentiment", "confidence", "tone", "review", "reason"]
    )
    writer.writeheader()
    writer.writerows(records)
    return output.getvalue()


if "history" not in st.session_state:
    st.session_state.history = []

if "review_input" not in st.session_state:
    st.session_state.review_input = (
        "Film achi thi or maza bhi aya magar Hero ka Role acha nai tha"
    )

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Control Center")
    model_choice = st.selectbox(
        "Gemini Model",
        options=["gemini-3.5-flash-lite", "gemini-3.5-flash"],
        index=0,
    )
    st.caption("Pipeline: `START` → `analyze_review` → `END`")

    st.divider()
    st.markdown("### 🧪 Try Sample Reviews")
    samples = {
        "🎬 Mixed Movie Review": "Film achi thi or maza bhi aya magar Hero ka Role acha nai tha",
        "⭐ Positive Service": "Delivery bohat fast thi aur product ki quality bilkul top notch nikli, zabardast!",
        "⚠️ Negative Experience": "Support team ne bilkul help nahi ki aur app bar bar crash ho rahi thi.",
        "⚖️ Neutral Feedback": "Order time par mil gaya, packing normal thi aur price market ke mutabiq hai.",
    }
    for label, sample_text in samples.items():
        if st.button(label, use_container_width=True):
            st.session_state.review_input = sample_text
            st.rerun()

    st.divider()
    if st.session_state.history:
        st.download_button(
            "⬇️ Export Log (CSV)",
            data=build_csv(st.session_state.history),
            file_name="sentiment_analysis_log.csv",
            mime="text/csv",
            use_container_width=True,
        )
    if st.button("🗑️ Clear Session Log", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# Hero Banner
st.markdown(
    """
    <div class="studio-header">
        <div class="studio-pill">LANGGRAPH • GEMINI STRUCTURED AI</div>
        <h1>✨ PulseGraph Sentiment Studio</h1>
        <p>Analyze customer, product, and entertainment reviews across English &amp; Roman Urdu with real-time confidence scoring</p>
    </div>
    """,
    unsafe_allow_html=True,
)

api_key = get_api_key()
if not api_key:
    st.error(
        "`GOOGLE_API_KEY` nahi mili. Local par `.env` file aur Streamlit Cloud par Secrets mein `GOOGLE_API_KEY` set karein."
    )
    st.stop()

workflow = build_workflow(api_key, model_choice)

# Metrics Row
history = st.session_state.history
total_count = len(history)
pos_count = sum(1 for item in history if item["sentiment"] == "Positive")
neg_count = sum(1 for item in history if item["sentiment"] == "Negative")
neu_count = sum(1 for item in history if item["sentiment"] == "Neutral")

c1, c2, c3, c4 = st.columns(4, gap="medium")
kpi_specs = [
    (c1, "Total Reviews", str(total_count), "#0f172a"),
    (c2, "Positive", str(pos_count), "#15803d"),
    (c3, "Negative", str(neg_count), "#b91c1c"),
    (c4, "Neutral", str(neu_count), "#b45309"),
]
for col, label, val, color in kpi_specs:
    with col:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value" style="color:{color};">{val}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# Sentiment Ratio Bar
if total_count > 0:
    pos_pct = (pos_count / total_count) * 100
    neg_pct = (neg_count / total_count) * 100
    neu_pct = (neu_count / total_count) * 100
    st.markdown(
        f"""
        <div style="margin-top: 1rem; margin-bottom: 0.3rem;">
            <div style="display:flex; justify-content:space-between; font-size:0.8rem; color:#475569; font-weight:600;">
                <span>Sentiment Split</span>
                <span>Positive {pos_pct:.0f}% • Negative {neg_pct:.0f}% • Neutral {neu_pct:.0f}%</span>
            </div>
            <div class="dist-bar">
                <div style="width:{pos_pct}%; background:#22c55e;"></div>
                <div style="width:{neg_pct}%; background:#ef4444;"></div>
                <div style="width:{neu_pct}%; background:#f59e0b;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# Main Workspace
left_col, right_col = st.columns([1.1, 1], gap="large")

with left_col:
    st.markdown('<div class="panel-card"><div class="panel-title">📝 Review Workbench</div>', unsafe_allow_html=True)
    review_text = st.text_area(
        "Review text",
        key="review_input",
        height=155,
        label_visibility="collapsed",
        placeholder="Yahan apna review likhein...",
    )
    char_count = len(review_text.strip())
    st.caption(f"Characters: {char_count} • Active Model: `{model_choice}`")

    if st.button("🚀 Analyze with LangGraph", type="primary", use_container_width=True):
        cleaned = review_text.strip()
        if not cleaned:
            st.warning("Pehle koi review text likhein.")
        else:
            with st.spinner("LangGraph workflow execute ho raha hai..."):
                try:
                    output = workflow.invoke({"review": cleaned})
                    st.session_state.history.insert(
                        0,
                        {
                            "time": datetime.now().strftime("%H:%M:%S"),
                            "review": cleaned,
                            "sentiment": output["sentiment"],
                            "confidence": output["confidence"],
                            "tone": output["tone"],
                            "reason": output["reason"],
                        },
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Processing error: {exc}")
    st.markdown("</div>", unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="panel-card"><div class="panel-title">🎯 Live Insight Card</div>', unsafe_allow_html=True)
    if history:
        latest = history[0]
        sent = latest["sentiment"]
        badge_cls = (
            "badge-pos"
            if sent == "Positive"
            else ("badge-neg" if sent == "Negative" else "badge-neu")
        )
        st.markdown(
            f"""
            <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem;">
                <span class="{badge_cls}">{sent.upper()}</span>
                <span style="color:#64748b; font-size:0.84rem; font-weight:600;">
                    Tone: {latest['tone']} · {latest['time']}
                </span>
            </div>
            <div class="reason-box">{latest['reason']}</div>
            <div style="display:flex; justify-content:space-between; font-size:0.84rem; color:#334155; font-weight:600; margin-bottom:0.25rem;">
                <span>Confidence Score</span>
                <span>{latest['confidence']}%</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(max(0, min(100, int(latest["confidence"]))) / 100)
    else:
        st.info("Koi review analyze karein—structured result, tone, aur confidence score yahan dikhega.")
    st.markdown("</div>", unsafe_allow_html=True)

# History Table
if history:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="panel-card"><div class="panel-title">🕒 Recent Analyses</div>', unsafe_allow_html=True)
    st.dataframe(
        [
            {
                "Time": row["time"],
                "Sentiment": row["sentiment"],
                "Confidence": f"{row['confidence']}%",
                "Tone": row["tone"],
                "Review": row["review"],
                "Explanation": row["reason"],
            }
            for row in history
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)
