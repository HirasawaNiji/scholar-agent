"""ScholarAgent UI (Streamlit): three panes around the copilot chat.

Talks to the FastAPI backend exclusively - the UI holds no business logic.
- sidebar: paper library (upload / list / quick-mode generate)
- left: copilot conversation; SSE events (thought / tool_call / tool_result /
  parse / draft / compile / faithfulness) render as a live agent trace
- right: PDF preview

Run: ``uv run streamlit run src/scholar_agent/ui/streamlit_app.py``
"""

from __future__ import annotations

import base64
import json
import os
import time

import httpx
import streamlit as st

API_BASE = os.getenv("SCHOLAR_API", "http://127.0.0.1:8000")

st.set_page_config(page_title="ScholarAgent", page_icon="🎓", layout="wide")

_EVENT_ICON = {
    "thought": "💭",
    "tool_call": "🔧",
    "tool_result": "📤",
    "parse": "📖",
    "retrieval": "🔎",
    "arxiv": "🛰️",
    "draft": "✍️",
    "edit": "📝",
    "compile": "⚙️",
    "faithfulness": "🛡️",
    "parsed": "📚",
    "plan": "🗺️",
    "error": "❌",
}


@st.cache_data(ttl=10)
def fetch_health() -> dict | None:
    try:
        resp = httpx.get(f"{API_BASE}/api/health", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPError:
        return None


@st.cache_data(ttl=10)
def fetch_documents() -> list[dict]:
    try:
        resp = httpx.get(f"{API_BASE}/api/documents", timeout=10)
        resp.raise_for_status()
        return resp.json().get("documents", [])
    except httpx.HTTPError:
        return []


def upload_pdf(file) -> dict | None:
    files = {"file": (file.name, file.getvalue(), "application/pdf")}
    with st.status(f"📥 Ingesting {file.name} ...", expanded=True) as status:
        try:
            resp = httpx.post(f"{API_BASE}/api/documents", files=files, timeout=600)
            resp.raise_for_status()
            info = resp.json()
            status.update(
                label=f"✅ {info['source_name']} parsed via {info['backend']} "
                f"({info['chunks']} chunks indexed)",
                state="complete",
            )
            return info
        except httpx.HTTPError as exc:
            status.update(label=f"❌ upload failed: {exc}", state="error")
            return None


def run_generation(doc_id: str) -> None:
    resp = httpx.post(f"{API_BASE}/api/generate", json={"doc_id": doc_id}, timeout=30)
    resp.raise_for_status()
    task_id = resp.json()["task_id"]

    log = st.empty()
    progress = st.progress(0.0, text="pipeline starting...")
    seen = 0
    while True:
        status = httpx.get(f"{API_BASE}/api/tasks/{task_id}", timeout=30).json()
        events = status.get("events", [])
        new_events = events[seen:]
        seen = len(events)

        lines = []
        for ev in new_events:
            d = ev.get("data", {})
            node = d.get("node") or ev.get("event")
            lines.append(f"`{node}` {d}")
        if lines:
            st.session_state.setdefault("pipeline_log", []).extend(lines)
        log.code("\n".join(st.session_state.pipeline_log[-25:]), language="text")

        progress.progress(min(0.95, seen / 14), text=f"{status['status']}...")

        if status["status"] in ("success", "failed"):
            break
        time.sleep(3)

    if status["status"] == "success":
        progress.progress(1.0, text="🎉 PDF generated")
        st.session_state["current_pdf_url"] = f"{API_BASE}/api/tasks/{task_id}/pdf"
        st.rerun()
    else:
        progress.progress(1.0, text="❌ generation failed")
        st.error(status.get("error") or status.get("result", {}).get("compile_summary", "unknown"))


def render_pdf_preview(url: str | None) -> None:
    if not url:
        st.info("💡 Generate or compile a document and the PDF preview appears here.")
        return
    try:
        content = httpx.get(url, timeout=60).content
    except httpx.HTTPError as exc:
        st.warning(f"preview unavailable: {exc}")
        return
    b64 = base64.b64encode(content).decode()
    st.markdown(
        f'<iframe src="data:application/pdf;base64,{b64}" width="100%" height="860px" '
        f'type="application/pdf"></iframe>',
        unsafe_allow_html=True,
    )
    st.download_button("📥 Download PDF", content, file_name="ScholarAgent_output.pdf")


# ----------------------------------------------------------------------
# Copilot chat
# ----------------------------------------------------------------------
def ensure_session() -> str | None:
    if "copilot_session_id" not in st.session_state:
        try:
            resp = httpx.post(f"{API_BASE}/api/sessions", timeout=15)
            if resp.status_code == 503:
                detail = resp.json().get("detail", "LLM_API_KEY 未配置")
                st.warning(f"⚙️ 暂无法创建对话：{detail}")
                return None
            resp.raise_for_status()
            st.session_state.copilot_session_id = resp.json()["session_id"]
        except httpx.HTTPError as exc:
            st.error(f"cannot reach backend at {API_BASE}: {exc}")
            return None
    return st.session_state.copilot_session_id


def render_events_html(events: list[dict]) -> str:
    rows = []
    for ev in events:
        etype = ev.get("type", "?")
        icon = _EVENT_ICON.get(etype, "•")
        if etype == "tool_call":
            args = ev.get("args", {})
            detail = f"{ev.get('name')}({json.dumps(args, ensure_ascii=False)[:160]})"
        elif etype == "tool_result":
            detail = f"{ev.get('name')}: {str(ev.get('preview', ''))[:160]}"
        else:
            detail = str({k: v for k, v in ev.items() if k != "type"})[:220]
        rows.append(
            f'<div style="font-size:0.82rem;color:#6b7280;padding:1px 0;'
            f'border-left:2px solid #d1d5db;padding-left:8px;margin-left:6px;">'
            f"{icon} <code>{etype}</code> {detail}</div>"
        )
    return "\n".join(rows)


def send_chat(message: str) -> None:
    session_id = ensure_session()
    if not session_id:
        return
    st.session_state.setdefault("chat", []).append({"role": "user", "content": message})
    st.session_state.setdefault("chat_events", []).append([])

    live = st.empty()
    events: list[dict] = []
    final_text = ""
    try:
        with httpx.Client(timeout=None) as client:
            with client.stream(
                "POST",
                f"{API_BASE}/api/sessions/{session_id}/chat",
                json={"message": message},
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    event = json.loads(line[6:])
                    if event.get("type") == "final":
                        final_text = event.get("content", "")
                    else:
                        events.append(event)
                    live.markdown(render_events_html(events), unsafe_allow_html=True)
    except httpx.HTTPError as exc:
        st.error(f"chat stream failed: {exc}")
        return

    st.session_state.chat_events[-1] = events
    st.session_state.chat.append({"role": "assistant", "content": final_text or "(no answer)"})
    st.session_state["current_pdf_url"] = f"{API_BASE}/api/sessions/{session_id}/pdf"
    st.rerun()


def render_chat() -> None:
    chat = st.session_state.get("chat", [])
    chat_events = st.session_state.get("chat_events", [])
    for i, msg in enumerate(chat):
        if msg["role"] == "user":
            st.markdown(
                f'<div style="background:#eef2ff;border-radius:10px;padding:8px 12px;'
                f'margin:6px 0;"><b>🧑 You</b><br>{msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            if i - 1 >= 0 and chat_events and len(chat_events) > (i - 1) // 2:
                with st.expander("🤖 Agent trace", expanded=False):
                    st.markdown(render_events_html(chat_events[(i - 1) // 2]), unsafe_allow_html=True)
            st.markdown(
                f'<div style="background:#f0fdf4;border-radius:10px;padding:8px 12px;'
                f'margin:6px 0;"><b>🤖 ScholarAgent</b><br>{msg["content"]}</div>',
                unsafe_allow_html=True,
            )
    if not chat:
        st.info(
            "Try: *\"Search the library for the convergence proof, then plan a "
            '3-section note, draft them, verify citations and compile."*'
        )


# ----------------------------------------------------------------------
# Layout
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("📂 Paper Library")
    uploaded = st.file_uploader("Upload a PDF paper", type=["pdf"])
    if uploaded is not None and st.button("Ingest", type="primary", use_container_width=True):
        upload_pdf(uploaded)
        st.rerun()

    st.markdown("---")
    docs = fetch_documents()
    if not docs:
        st.caption("No documents yet. Upload one above (backend must be running).")
    for d in docs:
        st.markdown(f"- **{d['source_name']}** `{d['doc_id']}` ({d['backend']})")

    st.markdown("---")
    st.caption("⚡ Quick mode (no chat): one-click lecture notes from a single paper.")
    options = {f"{d['source_name']} ({d['doc_id'][:6]})": d["doc_id"] for d in docs}
    chosen = st.selectbox("Active paper", list(options.keys()) if options else ["-"])
    if options and st.button("⚡ Generate lecture notes", use_container_width=True):
        st.session_state.pop("pipeline_log", None)
        run_generation(options[chosen])

col_chat, col_pdf = st.columns([0.46, 0.54])

with col_chat:
    st.title("🎓 ScholarAgent")
    st.caption("Conversational academic writing copilot — the agent plans, retrieves, drafts, verifies and compiles.")
    health_info = fetch_health()
    if health_info is None:
        st.warning(f"⚠️ 无法连接后端服务 `{API_BASE}`，请先启动 FastAPI 后端。")
    elif not health_info.get("llm_configured", True):
        st.info(
            "⚙️ 未检测到 `LLM_API_KEY` 配置：当前可浏览界面与文献库，"
            "在项目根目录 `.env` 中填入 `LLM_API_KEY`（参考 `.env.example`）并重启后端后即可启用 Copilot 对话与生成。"
        )
    render_chat()
    if prompt := st.chat_input("Ask the copilot to research, write or revise..."):
        send_chat(prompt)

with col_pdf:
    st.subheader("📄 Live preview")
    render_pdf_preview(st.session_state.get("current_pdf_url"))
