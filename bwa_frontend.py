from __future__ import annotations

import json
import os
import re
import zipfile
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional, List, Iterator, Tuple

import pandas as pd
import streamlit as st

# -----------------------------
# Import your compiled LangGraph app
# -----------------------------
from bwa_backend import app


# -----------------------------
# Helpers
# -----------------------------
def safe_slug(title: str) -> str:
    s = title.strip().lower()
    s = re.sub(r"[^a-z0-9 _-]+", "", s)
    s = re.sub(r"\s+", "_", s).strip("_")
    return s or "blog"


def bundle_zip(md_text: str, md_filename: str, images_dir: Path) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(md_filename, md_text.encode("utf-8"))

        if images_dir.exists() and images_dir.is_dir():
            for p in images_dir.rglob("*"):
                if p.is_file():
                    z.write(p, arcname=str(p))
    return buf.getvalue()


def images_zip(images_dir: Path) -> Optional[bytes]:
    if not images_dir.exists() or not images_dir.is_dir():
        return None
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in images_dir.rglob("*"):
            if p.is_file():
                z.write(p, arcname=str(p))
    return buf.getvalue()


def try_stream(graph_app, inputs: Dict[str, Any]) -> Iterator[Tuple[str, Any]]:
    """
    Stream graph progress if available; else invoke.
    Yields ("updates"/"values"/"final", payload).

    IMPORTANT: this used to call graph_app.invoke(inputs) again *after*
    streaming, which re-ran the entire graph from scratch (double LLM
    calls, double Tavily searches, double image generation). Now the
    final state is reconstructed from what was already streamed.
    """
    accumulated: Dict[str, Any] = {}
    streamed_anything = False

    try:
        for step in graph_app.stream(inputs, stream_mode="updates"):
            streamed_anything = True
            yield ("updates", step)
            accumulated = extract_latest_state(accumulated, step)
        if streamed_anything:
            yield ("final", accumulated)
            return
    except Exception:
        accumulated = {}
        streamed_anything = False

    try:
        for step in graph_app.stream(inputs, stream_mode="values"):
            streamed_anything = True
            yield ("values", step)
            accumulated = extract_latest_state(accumulated, step)
        if streamed_anything:
            yield ("final", accumulated)
            return
    except Exception:
        pass

    # Only reached if streaming genuinely never worked at all.
    out = graph_app.invoke(inputs)
    yield ("final", out)


def extract_latest_state(current_state: Dict[str, Any], step_payload: Any) -> Dict[str, Any]:
    if isinstance(step_payload, dict):
        if len(step_payload) == 1 and isinstance(next(iter(step_payload.values())), dict):
            inner = next(iter(step_payload.values()))
            current_state.update(inner)
        else:
            current_state.update(step_payload)
    return current_state


# -----------------------------
# Markdown renderer that supports local images
# -----------------------------
_MD_IMG_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<src>[^)]+)\)")
_CAPTION_LINE_RE = re.compile(r"^\*(?P<cap>.+)\*$")


def _resolve_image_path(src: str) -> Path:
    src = src.strip().lstrip("./")
    return Path(src).resolve()


def render_markdown_with_local_images(md: str):
    matches = list(_MD_IMG_RE.finditer(md))
    if not matches:
        st.markdown(md, unsafe_allow_html=False)
        return

    parts: List[Tuple[str, str]] = []
    last = 0
    for m in matches:
        before = md[last : m.start()]
        if before:
            parts.append(("md", before))

        alt = (m.group("alt") or "").strip()
        src = (m.group("src") or "").strip()
        parts.append(("img", f"{alt}|||{src}"))
        last = m.end()

    tail = md[last:]
    if tail:
        parts.append(("md", tail))

    i = 0
    while i < len(parts):
        kind, payload = parts[i]

        if kind == "md":
            st.markdown(payload, unsafe_allow_html=False)
            i += 1
            continue

        alt, src = payload.split("|||", 1)

        caption = None
        if i + 1 < len(parts) and parts[i + 1][0] == "md":
            nxt = parts[i + 1][1].lstrip()
            if nxt.strip():
                first_line = nxt.splitlines()[0].strip()
                mcap = _CAPTION_LINE_RE.match(first_line)
                if mcap:
                    caption = mcap.group("cap").strip()
                    rest = "\n".join(nxt.splitlines()[1:])
                    parts[i + 1] = ("md", rest)

        if src.startswith("http://") or src.startswith("https://"):
            st.image(src, caption=caption or (alt or None), width='stretch')
        else:
            img_path = _resolve_image_path(src)
            if img_path.exists():
                st.image(str(img_path), caption=caption or (alt or None), width='stretch')
            else:
                st.warning(f"Image not found: `{src}` (looked for `{img_path}`)")

        i += 1


# -----------------------------
# Past blogs helpers
# -----------------------------
def list_past_blogs() -> List[Path]:
    """
    Returns .md files in current working directory, newest first.
    """
    cwd = Path(".")
    files = [p for p in cwd.glob("*.md") if p.is_file()]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files


def read_md_file(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def extract_title_from_md(md: str, fallback: str) -> str:
    """
    Use first '# ' heading as title if present.
    """
    for line in md.splitlines():
        if line.startswith("# "):
            t = line[2:].strip()
            return t or fallback
    return fallback


def load_blog_into_session(p: Path):
    md_text = read_md_file(p)
    st.session_state["last_out"] = {
        "plan": None,          # old files don't include plan
        "evidence": [],        # old files don't include evidence
        "image_specs": [],     # optional (not persisted)
        "final": md_text,      # markdown body
    }
    st.session_state["topic_prefill"] = extract_title_from_md(md_text, p.stem)
    # Jump the user straight to the preview after loading
    st.session_state["active_tab_hint"] = "preview"


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(
    page_title="Blog Writing Agent",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Modern styling ----
st.markdown(
    """
    <style>
        /* Overall app background */
        .stApp {
            background: linear-gradient(180deg, #0f1117 0%, #14161f 100%);
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background: #171923;
            border-right: 1px solid #2a2d3a;
        }
        section[data-testid="stSidebar"] .stButton button {
            width: 100%;
            border-radius: 10px;
            font-weight: 600;
            padding: 0.6rem 1rem;
            background: linear-gradient(135deg, #6366f1, #8b5cf6);
            border: none;
            color: white;
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        section[data-testid="stSidebar"] .stButton button:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 16px rgba(99, 102, 241, 0.35);
        }

        /* Headings */
        h1, h2, h3 {
            font-weight: 700 !important;
            letter-spacing: -0.02em;
        }

        /* Hero title block */
        .hero-title {
            font-size: 2.1rem;
            font-weight: 800;
            background: linear-gradient(135deg, #a78bfa, #60a5fa);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.1rem;
        }
        .hero-subtitle {
            color: #9ca3af;
            font-size: 0.95rem;
            margin-bottom: 1.4rem;
        }

        /* Tabs */
        button[data-baseweb="tab"] {
            border-radius: 8px 8px 0 0 !important;
            font-weight: 600;
        }
        div[data-baseweb="tab-list"] {
            gap: 4px;
            border-bottom: 1px solid #2a2d3a;
        }

        /* Cards for content blocks */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 14px !important;
        }

        /* Dataframes */
        div[data-testid="stDataFrame"] {
            border-radius: 10px;
            overflow: hidden;
        }

        /* Buttons everywhere */
        .stButton button {
            border-radius: 10px;
            font-weight: 600;
        }

        /* Download buttons */
        .stDownloadButton button {
            border-radius: 10px;
            font-weight: 600;
            background: #1f2937;
            border: 1px solid #374151;
            color: #e5e7eb;
        }
        .stDownloadButton button:hover {
            border-color: #6366f1;
            color: #a5b4fc;
        }

        /* Radio (past blogs list) */
        div[role="radiogroup"] label {
            padding: 0.35rem 0.6rem;
            border-radius: 8px;
        }
        div[role="radiogroup"] label:hover {
            background: #1f2230;
        }

        /* Status/info/warning boxes */
        div[data-testid="stAlert"] {
            border-radius: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="hero-title">✍️ Blog Writing Agent</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Generate research-backed blog posts with your LangGraph pipeline — plan, evidence, images, and export, all in one place.</div>',
    unsafe_allow_html=True,
)

# -----------------------------
# Sidebar: ONLY generation controls now
# -----------------------------
with st.sidebar:
    st.markdown("### 🧠 Generate New Blog")
    st.caption("Give it a topic and a date to anchor research recency.")
    topic = st.text_area(
        "Topic",
        height=120,
        value=st.session_state.get("topic_prefill", ""),
        placeholder="e.g. The state of on-device AI in 2026",
    )
    as_of = st.date_input("As-of date", value=date.today())
    run_btn = st.button("🚀 Generate Blog", type="primary")
    st.markdown("---")
    st.caption("💡 Tip: switch to the **Past Blogs** tab to reload or browse earlier drafts.")

# Storage for latest run
if "last_out" not in st.session_state:
    st.session_state["last_out"] = None

# -----------------------------
# Layout: tabs (Past Blogs now lives here instead of the sidebar)
# -----------------------------
tab_plan, tab_evidence, tab_preview, tab_images, tab_past, tab_logs = st.tabs(
    ["🧩 Plan", "🔎 Evidence", "📝 Markdown Preview", "🖼️ Images", "📂 Past Blogs", "🧾 Logs"]
)

logs: List[str] = []


def log(msg: str):
    logs.append(msg)


if run_btn:
    if not topic.strip():
        st.warning("Please enter a topic.")
        st.stop()

    inputs: Dict[str, Any] = {
        "topic": topic.strip(),
        "mode": "",
        "needs_research": False,
        "queries": [],
        "evidence": [],
        "plan": None,
        "as_of": as_of.isoformat(),
        "recency_days": 7,
        "sections": [],
        "merged_md": "",
        "md_with_placeholders": "",
        "image_specs": [],
        "final": "",
    }

    status = st.status("Running graph…", expanded=True)
    progress_area = st.empty()

    current_state: Dict[str, Any] = {}
    last_node = None

    for kind, payload in try_stream(app, inputs):
        if kind in ("updates", "values"):
            node_name = None
            if isinstance(payload, dict) and len(payload) == 1 and isinstance(next(iter(payload.values())), dict):
                node_name = next(iter(payload.keys()))
            if node_name and node_name != last_node:
                status.write(f"➡️ Node: `{node_name}`")
                last_node = node_name

            current_state = extract_latest_state(current_state, payload)

            summary = {
                "mode": current_state.get("mode"),
                "needs_research": current_state.get("needs_research"),
                "queries": current_state.get("queries", [])[:5] if isinstance(current_state.get("queries"), list) else [],
                "evidence_count": len(current_state.get("evidence", []) or []),
                "tasks": len((current_state.get("plan") or {}).get("tasks", [])) if isinstance(current_state.get("plan"), dict) else None,
                "images": len(current_state.get("image_specs", []) or []),
                "sections_done": len(current_state.get("sections", []) or []),
            }
            progress_area.json(summary)

            log(f"[{kind}] {json.dumps(payload, default=str)[:1200]}")

        elif kind == "final":
            out = payload
            st.session_state["last_out"] = out
            status.update(label="✅ Done", state="complete", expanded=False)
            log("[final] received final state")

# Render last result (if any)
out = st.session_state.get("last_out")

# --- Plan tab ---
with tab_plan:
    st.subheader("Plan")
    if not out:
        st.info("Enter a topic and click **Generate Blog**, or load one from **Past Blogs**.")
    else:
        plan_obj = out.get("plan")
        if not plan_obj:
            st.info("No plan found in output.")
        else:
            if hasattr(plan_obj, "model_dump"):
                plan_dict = plan_obj.model_dump()
            elif isinstance(plan_obj, dict):
                plan_dict = plan_obj
            else:
                plan_dict = json.loads(json.dumps(plan_obj, default=str))

            st.write("**Title:**", plan_dict.get("blog_title"))
            cols = st.columns(3)
            cols[0].write("**Audience:** " + str(plan_dict.get("audience")))
            cols[1].write("**Tone:** " + str(plan_dict.get("tone")))
            cols[2].write("**Blog kind:** " + str(plan_dict.get("blog_kind", "")))

            tasks = plan_dict.get("tasks", [])
            if tasks:
                df = pd.DataFrame(
                    [
                        {
                            "id": t.get("id"),
                            "title": t.get("title"),
                            "target_words": t.get("target_words"),
                            "requires_research": t.get("requires_research"),
                            "requires_citations": t.get("requires_citations"),
                            "requires_code": t.get("requires_code"),
                            "tags": ", ".join(t.get("tags") or []),
                        }
                        for t in tasks
                    ]
                ).sort_values("id")
                st.dataframe(df, width='stretch', hide_index=True)

                with st.expander("Task details"):
                    st.json(tasks)

# --- Evidence tab ---
with tab_evidence:
    st.subheader("Evidence")
    if not out:
        st.info("Enter a topic and click **Generate Blog**, or load one from **Past Blogs**.")
    else:
        evidence = out.get("evidence") or []
        if not evidence:
            st.info("No evidence returned (maybe closed_book mode or no Tavily key/results).")
        else:
            rows = []
            for e in evidence:
                if hasattr(e, "model_dump"):
                    e = e.model_dump()
                rows.append(
                    {
                        "title": e.get("title"),
                        "published_at": e.get("published_at"),
                        "source": e.get("source"),
                        "url": e.get("url"),
                    }
                )
            st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)

# --- Preview tab ---
with tab_preview:
    st.subheader("Markdown Preview")
    if not out:
        st.info("Enter a topic and click **Generate Blog**, or load one from **Past Blogs**.")
    else:
        final_md = out.get("final") or ""
        if not final_md:
            st.warning("No final markdown found.")
        else:
            render_markdown_with_local_images(final_md)

            plan_obj = out.get("plan")
            if hasattr(plan_obj, "blog_title"):
                blog_title = plan_obj.blog_title
            elif isinstance(plan_obj, dict):
                blog_title = plan_obj.get("blog_title", "blog")
            else:
                blog_title = extract_title_from_md(final_md, "blog")

            md_filename = f"{safe_slug(blog_title)}.md"
            st.download_button(
                "⬇️ Download Markdown",
                data=final_md.encode("utf-8"),
                file_name=md_filename,
                mime="text/markdown",
            )

            bundle = bundle_zip(final_md, md_filename, Path("images"))
            st.download_button(
                "📦 Download Bundle (MD + images)",
                data=bundle,
                file_name=f"{safe_slug(blog_title)}_bundle.zip",
                mime="application/zip",
            )

# --- Images tab ---
with tab_images:
    st.subheader("Images")
    if not out:
        st.info("Enter a topic and click **Generate Blog**, or load one from **Past Blogs**.")
    else:
        specs = out.get("image_specs") or []
        images_dir = Path("images")

        if not specs and not images_dir.exists():
            st.info("No images generated for this blog.")
        else:
            if specs:
                st.write("**Image plan:**")
                st.json(specs)

            if images_dir.exists():
                files = [p for p in images_dir.iterdir() if p.is_file()]
                if not files:
                    st.warning("images/ exists but is empty.")
                else:
                    for p in sorted(files):
                        st.image(str(p), caption=p.name, width='stretch')

                z = images_zip(images_dir)
                if z:
                    st.download_button(
                        "⬇️ Download Images (zip)",
                        data=z,
                        file_name="images.zip",
                        mime="application/zip",
                    )

# --- Past Blogs tab (moved out of the sidebar) ---
with tab_past:
    st.subheader("Past Blogs")

    past_files = list_past_blogs()
    if not past_files:
        st.caption("No saved blogs found (*.md in current folder).")
    else:
        options: List[str] = []
        file_by_label: Dict[str, Path] = {}
        for p in past_files[:50]:
            try:
                md_text = read_md_file(p)
                title = extract_title_from_md(md_text, p.stem)
            except Exception:
                title = p.stem
            label = f"{title}  ·  {p.name}"
            options.append(label)
            file_by_label[label] = p

        selected_label = st.radio(
            "Select a blog to load",
            options=options,
            index=0,
        )
        selected_md_file = file_by_label.get(selected_label)

        col_load, col_preview = st.columns([1, 3])
        with col_load:
            if st.button("📂 Load selected blog", type="primary"):
                if selected_md_file:
                    load_blog_into_session(selected_md_file)
                    st.success(f"Loaded '{selected_label}'. Check the Markdown Preview tab.")

        with col_preview:
            if selected_md_file:
                with st.expander("Quick preview", expanded=False):
                    render_markdown_with_local_images(read_md_file(selected_md_file))

# --- Logs tab ---
with tab_logs:
    st.subheader("Logs")
    if "logs" not in st.session_state:
        st.session_state["logs"] = []
    if logs:
        st.session_state["logs"].extend(logs)

    st.text_area("Event log", value="\n\n".join(st.session_state["logs"][-80:]), height=520)