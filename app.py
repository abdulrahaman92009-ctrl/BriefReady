import os
import json
import mimetypes
import tempfile
from typing import List, Literal
from pydantic import BaseModel, Field
import gradio as gr
import gradio.blocks as _gb
import gradio.components as _gc
from google import genai
from google.genai import types

class _NoAuth:
    pass

_gc.LoginButton = _NoAuth
_gb.components.LoginButton = _NoAuth

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
AUDIT_MODEL = "gemini-3.5-flash"
FALLBACK_MODEL = "gemini-3.5-flash-lite"

class TermItem(BaseModel):
    exact_quote: str = Field(description="Exact substring copied word-for-word from the source text.")
    category_reason: str = Field(description="Precise reason why this exact quote is clear, unclear, or vague.")
    business_impact: str = Field(description="Practical consequence or risk if left unclarified.")

class BriefReadyReport(BaseModel):
    forensic_reasoning: str = Field(description="Step-by-step internal audit before categorizing.")
    summary: str = Field(description="Factual 2-sentence summary strictly grounded in the text.")
    clear_terms: List[TermItem] = Field(description="Explicitly defined numbers, fixed dates, or deliverables.")
    unclear_terms: List[TermItem] = Field(description="Undefined dependencies, missing ownership, or open conditions.")
    vague_terms: List[TermItem] = Field(description="Subjective adjectives or unmeasurable promises.")
    editable_questions: List[str] = Field(description="Direct clarification questions referencing exact quotes.")
    risk_level: Literal["Low", "Medium", "High"]
    risk_note: str = Field(description="Concise justification citing the highest-risk quotes.")

def _build_parts(text: str, file_paths: list) -> list:
    parts = list()
    if text and text.strip():
        parts.append(types.Part.from_text(text=text.strip()))
    for path in (file_paths or list()):
        if not path or not os.path.exists(path):
            continue
        mime_type, _ = mimetypes.guess_type(path)
        if not mime_type:
            ext = os.path.splitext(path)[1].lower()
            mime_map = {
                ".pdf": "application/pdf", ".png": "image/png", ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg", ".webp": "image/webp", ".wav": "audio/wav",
                ".mp3": "audio/mp3", ".m4a": "audio/mp4", ".ogg": "audio/ogg",
                ".webm": "audio/webm", ".txt": "text/plain", ".md": "text/plain", ".csv": "text/csv",
            }
            mime_type = mime_map.get(ext, "text/plain")
        if mime_type.startswith("text/") or mime_type in ("application/json", "application/xml"):
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                parts.append(types.Part.from_text(text=f"\n[File: {os.path.basename(path)}]\n{f.read()}"))
        else:
            with open(path, "rb") as f:
                parts.append(types.Part.from_bytes(data=f.read(), mime_type=mime_type))
    return parts

def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    if isinstance(content, dict):
        return content.get("text", str(content))
    return str(content)

def _call_with_fallback(contents, config):
    try:
        return client.models.generate_content(model=AUDIT_MODEL, contents=contents, config=config)
    except Exception:
        return client.models.generate_content(model=FALLBACK_MODEL, contents=contents, config=config)

def analyze_message_gemini(message: str, context: str, file_paths: list, q_count: int, tone: str) -> BriefReadyReport:
    sys_prompt = (
        "You are BriefReady, a forensic contract and communication auditor. "
        "1. VERBATIM QUOTES ONLY: Every 'exact_quote' MUST appear word-for-word in the message or attached file. "
        "2. ZERO INVENTION: Never assume deadlines, budgets, revision counts, or deliverables not explicitly written. "
        "3. STRICT CLASSIFICATION: CLEAR = explicit numbers/dates; UNCLEAR = undefined dependencies/scope; VAGUE = subjective buzzwords. "
        "4. COMMERCIAL CHECK: Check for missing advance payment %, revision limits, IP ownership, and sign-off rules."
    )
    user_prompt = (
        f"Perform a forensic audit of this communication. Generate exactly {q_count} clarification questions in a {tone} tone.\n"
        f"ADDITIONAL CONTEXT: {context if context.strip() else 'None'}\n\n"
        f"SOURCE MESSAGE:\n{message if message.strip() else 'Audit the attached file(s) or voice recording.'}"
    )
    config = types.GenerateContentConfig(
        system_instruction=sys_prompt,
        response_mime_type="application/json",
        response_schema=BriefReadyReport,
        temperature=0.0,
    )
    response = _call_with_fallback(_build_parts(user_prompt, file_paths), config)
    return BriefReadyReport(**json.loads(response.text))

def render_three_cards_html(report: BriefReadyReport) -> str:
    def make_list(items, empty_msg):
        if not items:
            return f"<li><em>{empty_msg}</em></li>"
        return "".join(
            f"<li><span class='q-tag'>\"{i.exact_quote}\"</span> {i.category_reason} <span class='imp-note'>({i.business_impact})</span></li>"
            for i in items
        )

    clear_li = make_list(report.clear_terms, "No well-defined terms found")
    unclear_li = make_list(report.unclear_terms, "No unclear terms flagged")
    vague_li = make_list(report.vague_terms, "No vague terms flagged")

    return (
        f"<div class='br-summary-strip'>"
        f"<div><span class='sum-badge'>EXECUTIVE AUDIT</span> {report.summary}</div>"
        f"<span class='br-risk-pill risk-{report.risk_level.lower()}'>● {report.risk_level.upper()} RISK</span>"
        f"</div>"
        f"<div class='br-cards-grid'>"
        f"<div class='br-term-card card-clear'>"
        f"<div class='card-head'><span class='badge-icon icon-clear'>✓</span><div><div class='card-title'>Clear terms</div><div class='card-sub'>Well defined &amp; verified</div></div></div>"
        f"<hr class='card-divider'/><ul class='term-list'>{clear_li}</ul></div>"
        f"<div class='br-term-card card-unclear'>"
        f"<div class='card-head'><span class='badge-icon icon-unclear'>!</span><div><div class='card-title'>Unclear terms</div><div class='card-sub'>Needs scope &amp; detail</div></div></div>"
        f"<hr class='card-divider'/><ul class='term-list'>{unclear_li}</ul></div>"
        f"<div class='br-term-card card-vague'>"
        f"<div class='card-head'><span class='badge-icon icon-vague'>?</span><div><div class='card-title'>Vague terms</div><div class='card-sub'>Subjective / too broad</div></div></div>"
        f"<hr class='card-divider'/><ul class='term-list'>{vague_li}</ul></div>"
        f"</div>"
    )

def build_markdown_report(report: BriefReadyReport, edited_questions: str) -> str:
    lines = [
        "# BriefReady Forensic Analysis Report",
        f"**Risk Level:** {report.risk_level} — {report.risk_note}",
        f"**Executive Summary:** {report.summary}\n",
        "## Clear Terms (Well defined)",
        *[f"- **\"{x.exact_quote}\"**: {x.category_reason} *(Impact: {x.business_impact})*" for x in report.clear_terms],
        "\n## Unclear Terms (Need more detail)",
        *[f"- **\"{x.exact_quote}\"**: {x.category_reason} *(Impact: {x.business_impact})*" for x in report.unclear_terms],
        "\n## Vague Terms (Too broad)",
        *[f"- **\"{x.exact_quote}\"**: {x.category_reason} *(Impact: {x.business_impact})*" for x in report.vague_terms],
        "\n## Clarification Questions",
        edited_questions or "No questions generated."
    ]
    return "\n".join(lines)

def ask_general_gemini(history: list, prompt: str, file_paths: list) -> str:
    contents = list()
    for turn in (history or list())[-10:]:
        role = "user" if turn.get("role") == "user" else "model"
        txt = _extract_text(turn.get("content", ""))
        if txt.strip():
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=txt)]))
    contents.append(types.Content(role="user", parts=_build_parts(prompt or "Respond to attached file/audio.", file_paths)))
    config = types.GenerateContentConfig(
        system_instruction="You are BriefReady AI, an accurate, helpful assistant for everyone.",
        temperature=0.3,
    )
    res = _call_with_fallback(contents, config)
    return res.text or "No response generated."

HERO_BANNER_HTML = "<div class='br-hero'><div class='br-logo-3d' style='font-size:40px;'>✉️✨</div><div class='br-divider'></div><div class='br-hero-text'><div class='br-brand'><span class='brand-white'>Brief</span><span class='brand-accent'>Ready</span><span class='pro-tag'>AI</span></div><div class='br-tagline'>Understand the message. Identify uncertainty. Make informed decisions.</div></div></div>"

THINKING_HTML = "<div class='br-thinking'><span>Forensic Analysis &amp; Thinking</span><span class='br-bounce'>✨ 🔍</span></div>"

CUSTOM_CSS = """
@import url('https://googleapis.com');
body, .gradio-container { background: radial-gradient(ellipse at top, #131B2E 0%, #090D16 70%) !important; font-family: 'Plus Jakarta Sans', sans-serif !important; color: #F1F5F9 !important; }
.progress-text, .meta-text { display: none !important; }
.br-hero { background: linear-gradient(125deg, #17153B, #2E236C, #1D4ED8, #0F766E); border-radius: 22px; padding: 22px 30px; display: flex; align-items: center; gap: 22px; box-shadow: 0 20px 44px rgba(15, 23, 42, 0.55); border: 1px solid rgba(129, 140, 248, 0.35); margin-bottom: 18px; }
.br-divider { width: 1.5px; height: 50px; background: rgba(255,255,255,0.25); }
.br-brand { font-size: 34px; font-weight: 800; display: flex; align-items: center; gap: 8px; }
.brand-white { color: #FFFFFF; } .brand-accent { color: #67E8F9; }
