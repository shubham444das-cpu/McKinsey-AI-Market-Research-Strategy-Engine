
# ============================================================
# SEARCH PROVIDER FIX
# McKinsey AI Market Research & Strategy Engine
# ============================================================

import os
import time
import logging
from typing import Dict, List
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

SearchResult = Dict[str, str]

# Provider priority: avoid Gemini quota consumption for web search.
_AUTO_ORDER = ["tavily", "googlesearch", "gemini"]

# In auto mode, a provider that raised (blocked / rate-limited) is skipped for a
# while, so every remaining query doesn't wait for the same failure again.
_COOLDOWN_SECONDS = 300
_cooldown_until: Dict[str, float] = {}


def _search_googlesearch(
    query: str,
    max_results: int
) -> List[SearchResult]:
    """Google Search fallback."""

    from googlesearch import search

    results = []

    for item in search(
        query,
        num_results=max_results,
        advanced=True,
        sleep_interval=1,
        timeout=10
    ):
        url = getattr(item, "url", "")

        if not url.startswith("http"):
            continue

        results.append({
            "url": url,
            "title": getattr(item, "title", "")
                     or urlparse(url).netloc,
            "snippet": getattr(item, "description", "") or ""
        })

    return results


def _search_tavily(
    query: str,
    max_results: int
) -> List[SearchResult]:
    """Tavily search API (free tier, works from cloud hosts). Needs TAVILY_API_KEY."""

    import requests

    key = os.getenv("TAVILY_API_KEY", "").strip()
    if not key:
        raise RuntimeError("TAVILY_API_KEY is not set")

    resp = requests.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
        },
        timeout=15,
    )
    resp.raise_for_status()

    results = []
    for item in resp.json().get("results", []):
        url = item.get("url", "")
        if not url.startswith("http"):
            continue
        results.append({
            "url": url,
            "title": item.get("title", "") or urlparse(url).netloc,
            "snippet": (item.get("content", "") or "")[:500],
        })
    return results


def _resolve_redirect(url: str) -> str:
    """Grounding links are vertexaisearch redirect URLs; resolve to the real page."""
    if "vertexaisearch.cloud.google.com" not in url:
        return url
    try:
        import requests

        resp = requests.get(url, allow_redirects=True, stream=True, timeout=5)
        final = resp.url
        resp.close()
        return final if final.startswith("http") else url
    except Exception:  # noqa: BLE001 - keep the redirect link if resolution fails
        return url


def _search_gemini_grounding(
    query: str,
    max_results: int
) -> List[SearchResult]:
    """Gemini 'Grounding with Google Search' (uses GEMINI_API_KEY)."""

    from google.genai import types

    from utils.llm_client import _get_client, _call_with_retry_and_fallback

    client = _get_client()

    def _call(model: str):
        return client.models.generate_content(
            model=model,
            contents=(
                "Search the web for: "
                f"{query}\n"
                "Briefly summarise the most relevant findings."
            ),
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
            ),
        )

    # mark_dead=False: "grounding not allowed for this key/model" must not stop
    # the planner/extractor from using the same model.
    resp = _call_with_retry_and_fallback(_call, mark_dead=False)

    candidates = getattr(resp, "candidates", None) or []
    meta = getattr(candidates[0], "grounding_metadata", None) if candidates else None
    chunks = (getattr(meta, "grounding_chunks", None) or []) if meta else []
    supports = (getattr(meta, "grounding_supports", None) or []) if meta else []

    # Collect the text segments Gemini tied to each source, to use as snippets.
    snippets: Dict[int, List[str]] = {}
    for sup in supports:
        text = getattr(getattr(sup, "segment", None), "text", "") or ""
        for idx in getattr(sup, "grounding_chunk_indices", None) or []:
            snippets.setdefault(idx, []).append(text)

    fallback_snippet = (getattr(resp, "text", "") or "").strip()[:300]

    results = []
    for i, chunk in enumerate(chunks):
        web = getattr(chunk, "web", None)
        uri = getattr(web, "uri", "") or ""
        if not uri:
            continue
        url = _resolve_redirect(uri)
        if not url.startswith("http"):
            continue
        results.append({
            "url": url,
            "title": getattr(web, "title", "") or urlparse(url).netloc,
            "snippet": " ".join(snippets.get(i, []))[:500] or fallback_snippet,
        })
        if len(results) >= max_results:
            break

    return results


# Name -> function. Used by google_search() and by check_search.py.
_PROVIDERS = {
    "tavily": _search_tavily,
    "googlesearch": _search_googlesearch,
    "gemini": _search_gemini_grounding,
}


def google_search(
    query: str,
    max_results: int = 4
) -> List[SearchResult]:
    """
    Search with automatic fallback:
    Tavily (if keyed) -> Google -> Gemini.
    """

    choice = os.getenv(
        "SEARCH_PROVIDER",
        "auto"
    ).strip().lower()

    order = (
        _AUTO_ORDER
        if choice == "auto"
        else [choice]
    )

    errors = []
    seen = set()

    for name in order:

        if (
            choice == "auto"
            and name == "tavily"
            and not os.getenv("TAVILY_API_KEY", "").strip()
        ):
            continue  # not configured: skip silently in auto mode

        if (
            choice == "auto"
            and name != order[-1]
            and _cooldown_until.get(name, 0) > time.time()
        ):
            errors.append(f"{name}: skipped (recently failed)")
            continue

        provider = _PROVIDERS.get(name)

        if provider is None:
            errors.append(f"{name}: unknown provider")
            continue

        try:
            results = provider(query, max_results)

            valid_results = []

            for result in results:

                url = result.get("url", "")

                if (
                    url.startswith("http")
                    and url not in seen
                ):
                    seen.add(url)

                    valid_results.append({
                        "url": url,
                        "title": result.get("title", ""),
                        "snippet": result.get("snippet", "")
                    })

            if valid_results:
                logger.info(
                    "Search successful using %s: %s results",
                    name,
                    len(valid_results)
                )

                return valid_results[:max_results]

            errors.append(f"{name}: no usable results")

        except Exception as exc:
            logger.warning(
                "%s search failed: %s",
                name,
                exc
            )

            errors.append(
                f"{name}: {type(exc).__name__}: {exc}"
            )
            _cooldown_until[name] = time.time() + _COOLDOWN_SECONDS

    raise RuntimeError(
        "All search providers failed: "
        + " | ".join(errors)
    )
