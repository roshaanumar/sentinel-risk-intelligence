"""Web search with DuckDuckGo (no API key needed)."""
from ddgs import DDGS


def web_search(query, max_results=5):
    """Return a list of {title, href, body}. Returns [] if the search fails."""
    try:
        return DDGS().text(query, max_results=max_results)
    except Exception as e:
        print(f"Web search error: {e}")
        return []
