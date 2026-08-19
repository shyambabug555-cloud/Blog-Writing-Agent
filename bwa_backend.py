from __future__ import annotations

import operator
import os
import re
import base64
import requests
import huggingface_hub
from huggingface_hub import InferenceClient
from datetime import date, timedelta
from pathlib import Path
from typing import TypedDict, List, Optional, Literal, Annotated

from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# Blog Writer (Router → (Research?) → Orchestrator → Workers → ReducerWithImages)
# Patches image capability using your 3-node reducer flow:
#   merge_content -> decide_images -> generate_and_place_images
# ============================================================


# -----------------------------
# 1) Schemas
# -----------------------------
class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(..., description="One sentence describing what the reader should do/understand.")
    bullets: List[str] = Field(..., min_length=3, max_length=6)
    target_words: int = Field(..., description="Target words (120–550).")

    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False


class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]


class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None  # ISO "YYYY-MM-DD" preferred
    snippet: Optional[str] = None
    source: Optional[str] = None


class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    reason: str
    queries: List[str] = Field(default_factory=list)
    max_results_per_query: int = Field(5)


class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)


# ---- Image planning schema (ported from your image flow) ----
class ImageSpec(BaseModel):
    placeholder: str = Field(..., description="e.g. [[IMAGE_1]]")
    filename: str = Field(..., description="Save under images/, e.g. qkv_flow.png")
    alt: str
    caption: str
    prompt: str = Field(..., description="Prompt to send to the image model.")
    size: Literal["1024x1024", "1024x1536", "1536x1024"] = "1024x1024"
    quality: Literal["low", "medium", "high"] = "medium"


class GlobalImagePlan(BaseModel):
    md_with_placeholders: str
    images: List[ImageSpec] = Field(default_factory=list)

class State(TypedDict):
    topic: str

    # routing / research
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]

    # recency
    as_of: str
    recency_days: int

    # workers
    sections: Annotated[List[tuple[int, str]], operator.add]  # (task_id, section_md)

    # reducer/image
    merged_md: str
    md_with_placeholders: str
    image_specs: List[dict]

    final: str


# -----------------------------
# 2) LLM
# -----------------------------
llm = ChatOpenAI(
    model="openai/gpt-4.1-mini",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    max_tokens=2000,
    temperature=0,
)

# -----------------------------
# 3) Router
# -----------------------------
ROUTER_SYSTEM = """You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Modes:
- closed_book (needs_research=false): evergreen concepts.
- hybrid (needs_research=true): evergreen + needs up-to-date examples/tools/models.
- open_book (needs_research=true): volatile weekly/news/"latest"/pricing/policy.

If needs_research=true:
- Output 3–10 high-signal, scoped queries.
- For open_book weekly roundup, include queries reflecting last 7 days.
"""

def router_node(state: State) -> dict:
    decider = llm.with_structured_output(RouterDecision)
    decision = decider.invoke(
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {state['topic']}\nAs-of date: {state['as_of']}"),
        ]
    )

    if decision.mode == "open_book":
        recency_days = 7
    elif decision.mode == "hybrid":
        recency_days = 45
    else:
        recency_days = 3650

    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,
        "recency_days": recency_days,
    }

def route_next(state: State) -> str:
    return "research" if state["needs_research"] else "orchestrator"

# -----------------------------
# 4) Research (Tavily)
# -----------------------------
def _get_tavily_tool(max_results: int):
    """
    Try the new langchain_tavily package first. langchain_community's
    TavilySearchResults is deprecated / will be removed in LangChain 1.0
    and can raise ImportError on newer installs, which the caller used
    to swallow silently. If neither is importable, we now say so clearly.
    """
    try:
        from langchain_tavily import TavilySearch
        print("ℹ️ Using langchain_tavily.TavilySearch")
        return TavilySearch(max_results=max_results)
    except ImportError:
        pass

    try:
        from langchain_community.tools.tavily_search import TavilySearchResults
        print("ℹ️ Using langchain_community TavilySearchResults (deprecated)")
        return TavilySearchResults(max_results=max_results)
    except ImportError as e:
        print("❌ No working Tavily integration installed.")
        print("   Fix: pip install -U langchain-tavily")
        print("   ImportError:", str(e))
        return None


def _tavily_search(query: str, max_results: int = 5) -> List[dict]:

    api_key = os.getenv("TAVILY_API_KEY")

    if not api_key:
        print("❌ TAVILY_API_KEY is missing")
        return []

    print(f"\n🔎 Tavily search: {query}")

    try:
        tool = _get_tavily_tool(max_results)

        if tool is None:
            return []

        results = tool.invoke({
            "query": query
        })

        # langchain_tavily's TavilySearch returns {"results": [...]},
        # langchain_community's TavilySearchResults returns a list directly.
        if isinstance(results, dict):
            results = results.get("results", [])

        print(
            f"✅ Tavily returned {len(results or [])} results"
        )

        out = []

        for r in results or []:

            out.append({
                "title": r.get("title") or "",
                "url": r.get("url") or "",
                "snippet": (
                    r.get("content")
                    or r.get("snippet")
                    or ""
                ),
                "published_at": (
                    r.get("published_date")
                    or r.get("published_at")
                ),
                "source": r.get("source"),
            })

        return out

    except Exception as e:

        print("\n❌ TAVILY ERROR")
        print("Type:", type(e).__name__)
        print("Error:", str(e))
        print()

        return []

def _iso_to_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except Exception:
        return None

RESEARCH_SYSTEM = """You are a research synthesizer.

Given raw web search results, produce EvidenceItem objects.

Rules:
- Only include items with a non-empty url.
- Prefer relevant + authoritative sources.
- Normalize published_at to ISO YYYY-MM-DD if reliably inferable; else null (do NOT guess).
- Keep snippets short.
- Deduplicate by URL.
"""

def research_node(state: State) -> dict:
    queries = (state.get("queries") or [])[:10]
    raw: List[dict] = []
    for q in queries:
        raw.extend(_tavily_search(q, max_results=6))

    print(f"\n📊 RESEARCH DEBUG: raw results collected across all queries = {len(raw)}")

    if not raw:
        print("📊 RESEARCH DEBUG: raw is empty -> evidence will be [] "
              "(check TAVILY_API_KEY / Tavily import errors above)")
        return {"evidence": []}

    extractor = llm.with_structured_output(EvidencePack)
    pack = extractor.invoke(
        [
            SystemMessage(content=RESEARCH_SYSTEM),
            HumanMessage(
                content=(
                    f"As-of date: {state['as_of']}\n"
                    f"Recency days: {state['recency_days']}\n\n"
                    f"Raw results:\n{raw}"
                )
            ),
        ]
    )

    print(f"📊 RESEARCH DEBUG: LLM extracted {len(pack.evidence)} evidence items before dedup")

    dedup = {}
    for e in pack.evidence:
        if e.url:
            dedup[e.url] = e
    evidence = list(dedup.values())

    print(f"📊 RESEARCH DEBUG: {len(evidence)} evidence items after dedup")

    if state.get("mode") == "open_book":
        as_of = date.fromisoformat(state["as_of"])
        cutoff = as_of - timedelta(days=int(state["recency_days"]))

        no_date_count = sum(1 for e in evidence if _iso_to_date(e.published_at) is None)
        if no_date_count:
            print(f"📊 RESEARCH DEBUG: {no_date_count} items have no parseable published_at "
                  f"(LLM was told not to guess dates) — keeping them instead of dropping, "
                  f"since dropping them was zeroing out evidence entirely.")

        filtered = []
        for e in evidence:
            d = _iso_to_date(e.published_at)
            # Keep items with a known recent date, AND items with an unknown
            # date (previously these were silently dropped, which was the
            # main reason evidence_count showed 0 for open_book topics).
            if d is None or d >= cutoff:
                filtered.append(e)
        evidence = filtered

        print(f"📊 RESEARCH DEBUG: {len(evidence)} evidence items after recency filter (mode=open_book)")

    return {"evidence": evidence}

# -----------------------------
# 5) Orchestrator (Plan)
# -----------------------------
ORCH_SYSTEM = """You are a senior technical writer and developer advocate.
Produce a highly actionable outline for a technical blog post.

Requirements:
- 5–9 tasks, each with goal + 3–6 bullets + target_words.
- Tags are flexible; do not force a fixed taxonomy.

Grounding:
- closed_book: evergreen, no evidence dependence.
- hybrid: use evidence for up-to-date examples; mark those tasks requires_research=True and requires_citations=True.
- open_book: weekly/news roundup:
  - Set blog_kind="news_roundup"
  - No tutorial content unless requested
  - If evidence is weak, plan should explicitly reflect that (don’t invent events).

Output must match Plan schema.
"""

def orchestrator_node(state: State) -> dict:
    planner = llm.with_structured_output(Plan)
    mode = state.get("mode", "closed_book")
    evidence = state.get("evidence", [])

    forced_kind = "news_roundup" if mode == "open_book" else None

    plan = planner.invoke(
        [
            SystemMessage(content=ORCH_SYSTEM),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\n"
                    f"Mode: {mode}\n"
                    f"As-of: {state['as_of']} (recency_days={state['recency_days']})\n"
                    f"{'Force blog_kind=news_roundup' if forced_kind else ''}\n\n"
                    f"Evidence:\n{[e.model_dump() for e in evidence][:16]}"
                )
            ),
        ]
    )
    if forced_kind:
        plan.blog_kind = "news_roundup"

    return {"plan": plan}


# -----------------------------
# 6) Fanout
# -----------------------------
def fanout(state: State):
    assert state["plan"] is not None
    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": state["mode"],
                "as_of": state["as_of"],
                "recency_days": state["recency_days"],
                "plan": state["plan"].model_dump(),
                "evidence": [e.model_dump() for e in state.get("evidence", [])],
            },
        )
        for task in state["plan"].tasks
    ]

# -----------------------------
# 7) Worker
# -----------------------------
WORKER_SYSTEM = """You are a senior technical writer and developer advocate.
Write ONE section of a technical blog post in Markdown.

Constraints:
- Cover ALL bullets in order.
- Target words ±15%.
- Output only section markdown starting with "## <Section Title>".

Scope guard:
- If blog_kind=="news_roundup", do NOT drift into tutorials (scraping/RSS/how to fetch).
  Focus on events + implications.

Grounding:
- If mode=="open_book": do not introduce any specific event/company/model/funding/policy claim unless supported by provided Evidence URLs.
  For each supported claim, attach a Markdown link ([Source](URL)).
  If unsupported, write "Not found in provided sources."
- If requires_citations==true (hybrid tasks): cite Evidence URLs for external claims.

Code:
- If requires_code==true, include at least one minimal snippet.
"""

def worker_node(payload: dict) -> dict:
    task = Task(**payload["task"])
    plan = Plan(**payload["plan"])
    evidence = [EvidenceItem(**e) for e in payload.get("evidence", [])]

    bullets_text = "\n- " + "\n- ".join(task.bullets)
    evidence_text = "\n".join(
        f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}"
        for e in evidence[:20]
    )

    section_md = llm.invoke(
        [
            SystemMessage(content=WORKER_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog title: {plan.blog_title}\n"
                    f"Audience: {plan.audience}\n"
                    f"Tone: {plan.tone}\n"
                    f"Blog kind: {plan.blog_kind}\n"
                    f"Constraints: {plan.constraints}\n"
                    f"Topic: {payload['topic']}\n"
                    f"Mode: {payload.get('mode')}\n"
                    f"As-of: {payload.get('as_of')} (recency_days={payload.get('recency_days')})\n\n"
                    f"Section title: {task.title}\n"
                    f"Goal: {task.goal}\n"
                    f"Target words: {task.target_words}\n"
                    f"Tags: {task.tags}\n"
                    f"requires_research: {task.requires_research}\n"
                    f"requires_citations: {task.requires_citations}\n"
                    f"requires_code: {task.requires_code}\n"
                    f"Bullets:{bullets_text}\n\n"
                    f"Evidence (ONLY cite these URLs):\n{evidence_text}\n"
                )
            ),
        ]
    ).content.strip()

    return {"sections": [(task.id, section_md)]}

# ============================================================
# 8) ReducerWithImages (subgraph)
#    merge_content -> decide_images -> generate_and_place_images
# ============================================================
# ============================================================
# 8) ReducerWithImages
#    merge_content -> decide_images -> generate_and_place_images
# ============================================================

from io import BytesIO
from PIL import Image
from huggingface_hub import InferenceClient


# ------------------------------------------------------------
# Merge content
# ------------------------------------------------------------
def merge_content(state: State) -> dict:
    plan = state["plan"]

    if plan is None:
        raise ValueError("merge_content called without plan.")

    ordered_sections = [
        md for _, md in sorted(
            state["sections"],
            key=lambda x: x[0]
        )
    ]

    body = "\n\n".join(ordered_sections).strip()

    merged_md = f"# {plan.blog_title}\n\n{body}\n"

    return {
        "merged_md": merged_md
    }


# ------------------------------------------------------------
# Image Decision
# ------------------------------------------------------------

DECIDE_IMAGES_SYSTEM = """
You are an expert technical editor.

Your task is to decide whether useful technical images or diagrams
should be included in the blog.

Rules:

1. Maximum 3 images.
2. For technical explainer, tutorial, architecture or system-design
   blogs, normally propose 1-3 useful diagrams.
3. Images must improve understanding.
4. Prefer:
   - architecture diagrams
   - workflow diagrams
   - system pipelines
   - agent loops
   - data-flow diagrams
   - conceptual technical illustrations
5. Avoid decorative images.
6. Use placeholders exactly:

   [[IMAGE_1]]
   [[IMAGE_2]]
   [[IMAGE_3]]

7. Every image must contain:
   - placeholder
   - filename
   - alt
   - caption
   - prompt
   - size
   - quality

8. Image prompts should be detailed enough for an image-generation
   model.

9. Do not put Markdown image syntax yourself.
10. Return strictly GlobalImagePlan.
"""


def decide_images(state: State) -> dict:

    planner = llm.with_structured_output(GlobalImagePlan)

    merged_md = state["merged_md"]
    plan = state["plan"]

    if plan is None:
        raise ValueError("decide_images called without plan.")

    image_plan = planner.invoke(
        [
            SystemMessage(
                content=DECIDE_IMAGES_SYSTEM
            ),

            HumanMessage(
                content=(
                    f"Blog kind: {plan.blog_kind}\n"
                    f"Topic: {state['topic']}\n"
                    f"Blog title: {plan.blog_title}\n\n"

                    "Analyze this blog and create useful technical "
                    "image/diagram specifications.\n\n"

                    f"{merged_md}"
                )
            )
        ]
    )

    image_specs = [
        img.model_dump()
        for img in image_plan.images[:3]
    ]

    print("\n========================================")
    print("IMAGE PLANNING")
    print("========================================")

    print("Images requested:", len(image_specs))

    for img in image_specs:
        print(
            f"- {img.get('placeholder')} "
            f"{img.get('filename')}"
        )

    print("========================================\n")

    return {
        "md_with_placeholders":
            image_plan.md_with_placeholders,

        "image_specs":
            image_specs
    }


# ============================================================
# Hugging Face Image Generator
# ============================================================

def _get_huggingface_client() -> InferenceClient:

    token = os.getenv("HF_TOKEN")

    if not token:
        raise RuntimeError(
            "HF_TOKEN is not set.\n"
            "Add this to your .env file:\n\n"
            "HF_TOKEN=hf_xxxxxxxxxxxxxxxxx"
        )

    return InferenceClient(
        provider="auto",
        api_key=token
    )


def _huggingface_generate_image_bytes(
    prompt: str,
    size: str = "1024x1024"
) -> bytes:

    client = _get_huggingface_client()

    print("\n----------------------------------------")
    print("GENERATING IMAGE")
    print("----------------------------------------")
    print("Model: black-forest-labs/FLUX.1-schnell")
    print("Size:", size)
    print("Prompt:")
    print(prompt)
    print("----------------------------------------")

    image = client.text_to_image(
        prompt=prompt,
        model="black-forest-labs/FLUX.1-schnell"
    )

    if image is None:
        raise RuntimeError(
            "Hugging Face returned no image."
        )

    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)

    buffer = BytesIO()

    image.save(
        buffer,
        format="PNG"
    )

    image_bytes = buffer.getvalue()

    if not image_bytes:
        raise RuntimeError(
            "Generated image is empty."
        )

    print(
        f"Image generated successfully: "
        f"{len(image_bytes)} bytes"
    )

    return image_bytes


# ============================================================
# Filename Safety
# ============================================================

def _safe_slug(title: str) -> str:

    s = title.strip().lower()

    s = re.sub(
        r"[^a-z0-9 _-]+",
        "",
        s
    )

    s = re.sub(
        r"\s+",
        "_",
        s
    )

    s = s.strip("_")

    return s or "blog"


def _safe_filename(filename: str) -> str:

    filename = Path(filename).name

    filename = re.sub(
        r"[^a-zA-Z0-9_.-]",
        "_",
        filename
    )

    if not filename.lower().endswith(".png"):
        filename += ".png"

    return filename


# ============================================================
# Generate + Replace Image Placeholders
# ============================================================

def generate_and_place_images(
    state: State
) -> dict:

    plan = state["plan"]

    if plan is None:
        raise ValueError(
            "generate_and_place_images called without plan."
        )

    md = (
        state.get("md_with_placeholders")
        or state["merged_md"]
    )

    image_specs = (
        state.get("image_specs")
        or []
    )

    print("\n========================================")
    print("IMAGE GENERATION STAGE")
    print("========================================")

    print(
        "Total image specifications:",
        len(image_specs)
    )

    # --------------------------------------------------------
    # No images
    # --------------------------------------------------------

    if not image_specs:

        print("No images requested.")

        filename = (
            f"{_safe_slug(plan.blog_title)}.md"
        )

        Path(filename).write_text(
            md,
            encoding="utf-8"
        )

        return {
            "final": md
        }

    # --------------------------------------------------------
    # Create images directory
    # --------------------------------------------------------

    images_dir = Path("images")

    images_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Generate images
    # --------------------------------------------------------

    for index, spec in enumerate(
        image_specs,
        start=1
    ):

        placeholder = spec.get(
            "placeholder",
            f"[[IMAGE_{index}]]"
        )

        filename = _safe_filename(
            spec.get(
                "filename",
                f"image_{index}.png"
            )
        )

        alt = spec.get(
            "alt",
            f"Technical diagram {index}"
        )

        caption = spec.get(
            "caption",
            ""
        )

        prompt = spec.get(
            "prompt",
            ""
        )

        output_path = (
            images_dir / filename
        )

        print("\n========================================")
        print(f"IMAGE {index}")
        print("========================================")
        print("Placeholder:", placeholder)
        print("Filename:", filename)
        print("Output:", output_path)
        print("Prompt:", prompt)

        # ----------------------------------------------------
        # Validate prompt
        # ----------------------------------------------------

        if not prompt.strip():

            print(
                "ERROR: Empty image prompt."
            )

            fallback = (
                f"> **[IMAGE GENERATION FAILED]**\n>\n"
                f"> **Alt:** {alt}\n>\n"
                f"> **Reason:** Empty image prompt.\n"
            )

            md = md.replace(
                placeholder,
                fallback
            )

            continue

        # ----------------------------------------------------
        # Existing image
        # ----------------------------------------------------

        if output_path.exists():

            print(
                "Image already exists. "
                "Skipping generation."
            )

        else:

            try:

                image_bytes = (
                    _huggingface_generate_image_bytes(
                        prompt=prompt,
                        size=spec.get(
                            "size",
                            "1024x1024"
                        )
                    )
                )

                output_path.write_bytes(
                    image_bytes
                )

                print(
                    "Saved:",
                    output_path
                )

            except Exception as e:

                print("\n!!!!!!!! IMAGE ERROR !!!!!!!!")
                print(
                    "Error type:",
                    type(e).__name__
                )
                print(
                    "Error:",
                    str(e)
                )
                print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n")

                fallback = (
                    f"> **[IMAGE GENERATION FAILED]** "
                    f"{caption}\n>\n"
                    f"> **Alt:** {alt}\n>\n"
                    f"> **Prompt:** {prompt}\n>\n"
                    f"> **Error:** {e}\n"
                )

                md = md.replace(
                    placeholder,
                    fallback
                )

                continue

        # ----------------------------------------------------
        # Replace placeholder with Markdown image
        # ----------------------------------------------------

        image_markdown = (
            f"![{alt}](images/{filename})\n"
            f"*{caption}*"
        )

        if placeholder in md:

            md = md.replace(
                placeholder,
                image_markdown
            )

            print(
                "Placeholder replaced."
            )

        else:

            print(
                f"WARNING: Placeholder "
                f"{placeholder} not found."
            )

    # --------------------------------------------------------
    # Save final markdown
    # --------------------------------------------------------

    markdown_filename = (
        f"{_safe_slug(plan.blog_title)}.md"
    )

    Path(markdown_filename).write_text(
        md,
        encoding="utf-8"
    )

    print("\n========================================")
    print("IMAGE GENERATION COMPLETE")
    print("========================================")

    print(
        "Markdown:",
        markdown_filename
    )

    print(
        "Images directory:",
        images_dir
    )

    print("========================================\n")

    return {
        "final": md
    }


# ============================================================
# Reducer Subgraph
# ============================================================

reducer_graph = StateGraph(State)

reducer_graph.add_node(
    "merge_content",
    merge_content
)

reducer_graph.add_node(
    "decide_images",
    decide_images
)

reducer_graph.add_node(
    "generate_and_place_images",
    generate_and_place_images
)

reducer_graph.add_edge(
    START,
    "merge_content"
)

reducer_graph.add_edge(
    "merge_content",
    "decide_images"
)

reducer_graph.add_edge(
    "decide_images",
    "generate_and_place_images"
)

reducer_graph.add_edge(
    "generate_and_place_images",
    END
)

reducer_subgraph = reducer_graph.compile()
# -----------------------------
# 9) Build main graph
# -----------------------------
g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("research", research_node)
g.add_node("orchestrator", orchestrator_node)
g.add_node("worker", worker_node)
g.add_node("reducer", reducer_subgraph)

g.add_edge(START, "router")
g.add_conditional_edges("router", route_next, {"research": "research", "orchestrator": "orchestrator"})
g.add_edge("research", "orchestrator")

g.add_conditional_edges("orchestrator", fanout, ["worker"])
g.add_edge("worker", "reducer")
g.add_edge("reducer", END)

app = g.compile()


if __name__ == "__main__":
    result = app.invoke({
        "topic": "What is Agentic AI?",
        "mode": "",
        "needs_research": False,
        "queries": [],
        "evidence": [],
        "plan": None,
        "as_of": date.today().isoformat(),
        "recency_days": 3650,
        "sections": [],
        "merged_md": "",
        "md_with_placeholders": "",
        "image_specs": [],
        "final": "",
    })

    print("\n========== FINAL OUTPUT ==========\n")
    print(result["final"])