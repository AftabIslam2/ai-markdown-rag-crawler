"""Core web crawling, boilerplate stripping, HTML-to-Markdown conversion, and RAG chunking."""

from __future__ import annotations

import asyncio
import logging
import re
from collections import deque
from typing import Any
from urllib.parse import urljoin, urlparse
from xml.etree import ElementTree

from bs4 import BeautifulSoup, NavigableString, Tag

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

SKIPPED_EXTENSIONS = (
    ".pdf",
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".svg",
    ".webp",
    ".ico",
    ".css",
    ".js",
    ".woff",
    ".woff2",
    ".ttf",
    ".zip",
    ".mp4",
    ".mp3",
)

BOILERPLATE_TAGS = ("script", "style", "noscript", "svg", "iframe", "template")
LAYOUT_BOILERPLATE_TAGS = ("nav", "footer", "aside", "header")
BOILERPLATE_ATTR_RE = re.compile(
    r"(cookie|consent|banner|sidebar|navbar|menu|breadcrumb|popup|modal|advert|promo)",
    re.IGNORECASE,
)


def normalize_url(raw_url: str) -> str:
    """Normalize a URL with HTTP/HTTPS scheme and strip fragments."""
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("URL cannot be empty.")

    if not re.match(r"^https?://", cleaned, flags=re.IGNORECASE):
        cleaned = f"https://{cleaned}"

    parsed = urlparse(cleaned)
    if not parsed.netloc:
        raise ValueError(f"Invalid URL: {raw_url}")

    path = parsed.path or "/"
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{path}{query}"


def extract_root_host(url: str) -> str:
    """Return lowercase hostname stripped of leading www."""
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def is_sitemap_url(url: str, content_type: str = "") -> bool:
    """Return True if URL or content type indicates an XML sitemap."""
    path = urlparse(url).path.lower()
    return path.endswith(".xml") or "xml" in content_type.lower()


def parse_sitemap_xml(xml_text: str) -> tuple[list[str], list[str]]:
    """Parse sitemap XML into (child_sitemap_urls, page_urls)."""
    try:
        root = ElementTree.fromstring(xml_text)
    except ElementTree.ParseError:
        return [], []

    tag_name = root.tag.lower()
    locs = [
        elem.text.strip()
        for elem in root.iter()
        if elem.tag.lower().endswith("loc") and elem.text and elem.text.strip()
    ]

    if tag_name.endswith("sitemapindex"):
        return locs, []
    return [], locs


def url_matches_filters(
    url: str,
    include_paths: list[str],
    exclude_paths: list[str],
) -> bool:
    """Check whether URL satisfies include/exclude path substring filters."""
    parsed = urlparse(url)
    path_lower = parsed.path.lower()

    if any(path_lower.endswith(ext) for ext in SKIPPED_EXTENSIONS):
        return False

    if exclude_paths and any(ex.lower() in path_lower for ex in exclude_paths if ex.strip()):
        return False

    inc = [i.strip().lower() for i in include_paths if i.strip()]
    if inc and not any(pattern in path_lower for pattern in inc):
        return False

    return True


def _remove_boilerplate(soup: BeautifulSoup) -> None:
    """Remove scripts, styles, navbars, footers, and common UI clutter in-place."""
    for tag in soup.find_all(BOILERPLATE_TAGS):
        tag.decompose()

    for tag in soup.find_all(LAYOUT_BOILERPLATE_TAGS):
        tag.decompose()

    for tag in soup.find_all(attrs={"role": re.compile(r"^(navigation|banner|contentinfo)$", re.I)}):
        tag.decompose()

    for tag in soup.find_all(attrs={"aria-hidden": "true"}):
        tag.decompose()

    for tag in list(soup.find_all(True)):
        if not isinstance(tag, Tag) or tag.attrs is None:
            continue
        if tag.name in ("html", "body", "main", "article"):
            continue
        classes = " ".join(tag.get("class") or [])
        tag_id = str(tag.get("id") or "")
        if BOILERPLATE_ATTR_RE.search(f"{classes} {tag_id}"):
            tag.decompose()


def _inline_to_markdown(node: Tag | NavigableString, base_url: str) -> str:
    """Convert inline HTML nodes into clean Markdown text."""
    if isinstance(node, NavigableString):
        return re.sub(r"\s+", " ", str(node))

    if not isinstance(node, Tag):
        return ""

    name = node.name.lower()
    if name == "br":
        return "\n"
    if name == "code" and (not node.parent or node.parent.name.lower() != "pre"):
        code_text = node.get_text(" ", strip=True)
        return f"`{code_text}`" if code_text else ""

    inner = "".join(_inline_to_markdown(child, base_url) for child in node.children).strip()
    if not inner:
        return ""

    if name in ("strong", "b"):
        return f"**{inner}**"
    if name in ("em", "i"):
        return f"*{inner}*"
    if name == "a":
        href = str(node.get("href") or "").strip()
        if not href or href.startswith(("javascript:", "#")):
            return inner
        abs_url = urljoin(base_url, href)
        return f"[{inner}]({abs_url})"

    return inner


def _table_to_markdown(table: Tag, base_url: str) -> str:
    """Convert an HTML <table> into a GitHub-flavored Markdown table."""
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        cells = [
            re.sub(r"\s+", " ", _inline_to_markdown(cell, base_url)).replace("|", "\\|").strip()
            for cell in tr.find_all(["th", "td"])
        ]
        if cells:
            rows.append(cells)

    if not rows:
        return ""

    col_count = max(len(r) for r in rows)
    padded = [r + [""] * (col_count - len(r)) for r in rows]
    header = "| " + " | ".join(padded[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(row) + " |" for row in padded[1:]]
    return "\n".join([header, separator, *body])


def _element_to_markdown_blocks(
    node: Tag,
    base_url: str,
    blocks: list[str],
) -> None:
    """Recursively convert block-level HTML elements into Markdown sections."""
    for child in node.children:
        if isinstance(child, NavigableString):
            text = re.sub(r"\s+", " ", str(child)).strip()
            if text:
                blocks.append(text)
            continue

        if not isinstance(child, Tag):
            continue

        name = child.name.lower()

        if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(name[1])
            heading_text = re.sub(r"\s+", " ", _inline_to_markdown(child, base_url)).strip()
            if heading_text:
                blocks.append(f"{'#' * level} {heading_text}")
            continue

        if name == "pre":
            code_tag = child.find("code")
            lang = ""
            if code_tag and code_tag.get("class"):
                for cls in code_tag.get("class", []):
                    if cls.startswith("language-"):
                        lang = cls[9:]
                        break
            code_text = (code_tag.get_text() if code_tag else child.get_text()).strip("\n")
            if code_text:
                blocks.append(f"```{lang}\n{code_text}\n```")
            continue

        if name in ("ul", "ol"):
            items: list[str] = []
            for idx, li in enumerate(child.find_all("li", recursive=False), start=1):
                item_text = re.sub(r"\s+", " ", _inline_to_markdown(li, base_url)).strip()
                if item_text:
                    prefix = f"{idx}." if name == "ol" else "-"
                    items.append(f"{prefix} {item_text}")
            if items:
                blocks.append("\n".join(items))
            continue

        if name == "blockquote":
            quote_text = re.sub(r"\s+", " ", _inline_to_markdown(child, base_url)).strip()
            if quote_text:
                blocks.append("\n".join(f"> {line}" for line in quote_text.splitlines()))
            continue

        if name == "table":
            table_md = _table_to_markdown(child, base_url)
            if table_md:
                blocks.append(table_md)
            continue

        if name == "p":
            para = re.sub(r"\s+", " ", _inline_to_markdown(child, base_url)).strip()
            if para:
                blocks.append(para)
            continue

        if name in ("hr",):
            blocks.append("---")
            continue

        _element_to_markdown_blocks(child, base_url, blocks)


def html_to_markdown(
    html_text: str,
    base_url: str,
    strip_boilerplate: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Convert HTML page to clean Markdown and extract page metadata."""
    soup = BeautifulSoup(html_text, "html.parser")

    title = soup.title.get_text(" ", strip=True) if soup.title else None
    meta_desc = None
    desc_tag = soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)})
    if desc_tag and desc_tag.get("content"):
        meta_desc = str(desc_tag["content"]).strip()

    canonical_url = None
    canonical_tag = soup.find("link", attrs={"rel": re.compile(r"canonical", re.I)})
    if canonical_tag and canonical_tag.get("href"):
        canonical_url = urljoin(base_url, str(canonical_tag["href"]).strip())

    html_tag = soup.find("html")
    lang = str(html_tag.get("lang")).strip() if html_tag and html_tag.get("lang") else None

    if strip_boilerplate:
        _remove_boilerplate(soup)

    content_root = soup.find("main") or soup.find("article") or soup.body or soup
    blocks: list[str] = []
    _element_to_markdown_blocks(content_root, base_url, blocks)

    markdown = "\n\n".join(block for block in blocks if block.strip())
    markdown = re.sub(r"\n{3,}", "\n\n", markdown).strip()

    headings_count = len(re.findall(r"^#{1,6}\s+", markdown, flags=re.MULTILINE))
    word_count = len(markdown.split()) if markdown else 0
    estimated_tokens = max(1, round(len(markdown) / 4)) if markdown else 0

    metadata = {
        "title": title or None,
        "metaDescription": meta_desc or None,
        "canonicalUrl": canonical_url,
        "language": lang,
        "headingsCount": headings_count,
        "wordCount": word_count,
        "estimatedTokens": estimated_tokens,
    }
    return markdown, metadata


def chunk_markdown(markdown: str, chunk_size: int) -> list[str]:
    """Split Markdown cleanly along paragraph boundaries up to chunk_size chars."""
    if chunk_size <= 0 or not markdown:
        return []

    paragraphs = markdown.split("\n\n")
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            current = ""

        if len(para) <= chunk_size:
            current = para
        else:
            for idx in range(0, len(para), chunk_size):
                chunks.append(para[idx : idx + chunk_size])

    if current:
        chunks.append(current)
    return chunks


def extract_same_host_links(
    html_text: str,
    base_url: str,
    include_paths: list[str],
    exclude_paths: list[str],
) -> list[str]:
    """Extract normalized same-host links matching include/exclude filters."""
    soup = BeautifulSoup(html_text, "html.parser")
    root_host = extract_root_host(base_url)
    links: list[str] = []
    seen: set[str] = set()

    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue

        absolute = urljoin(base_url, href)
        parsed = urlparse(absolute)
        if parsed.scheme not in ("http", "https"):
            continue
        if extract_root_host(absolute) != root_host:
            continue

        clean = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{parsed.path or '/'}"
        if clean in seen:
            continue
        if not url_matches_filters(clean, include_paths, exclude_paths):
            continue
        seen.add(clean)
        links.append(clean)

    return links


async def _expand_sitemap(
    client: Any,
    sitemap_url: str,
    *,
    max_urls: int,
    depth: int = 0,
    logger: logging.Logger | None = None,
) -> list[str]:
    """Recursively collect page URLs from an XML sitemap (up to depth 2)."""
    if depth > 2:
        return []
    try:
        resp = await client.get(sitemap_url, follow_redirects=True)
        if resp.status_code != 200:
            return []
    except Exception as exc:
        if logger:
            logger.warning("Failed to fetch sitemap %s: %s", sitemap_url, exc)
        return []

    child_sitemaps, page_urls = parse_sitemap_xml(resp.text)
    collected = list(page_urls[:max_urls])

    for child_url in child_sitemaps:
        if len(collected) >= max_urls:
            break
        remaining = max_urls - len(collected)
        nested = await _expand_sitemap(
            client,
            child_url,
            max_urls=remaining,
            depth=depth + 1,
            logger=logger,
        )
        collected.extend(nested)

    return collected[:max_urls]


async def crawl_to_markdown(
    client: Any,
    start_urls: list[str],
    *,
    max_pages: int = 25,
    max_depth: int = 1,
    strip_boilerplate: bool = True,
    include_paths: list[str] | None = None,
    exclude_paths: list[str] | None = None,
    chunk_size_chars: int = 0,
    max_concurrency: int = 5,
    on_item: Any = None,
    logger: logging.Logger | None = None,
) -> int:
    """BFS crawl websites/sitemaps and emit LLM-ready Markdown dataset items."""
    inc = include_paths or []
    exc = exclude_paths or []

    queue: deque[tuple[str, int]] = deque()
    visited: set[str] = set()

    for raw in start_urls:
        try:
            norm = normalize_url(raw)
        except ValueError as err:
            if logger:
                logger.warning("Skipping invalid URL %r: %s", raw, err)
            continue

        if is_sitemap_url(norm):
            sitemap_pages = await _expand_sitemap(client, norm, max_urls=max_pages, logger=logger)
            for sp_url in sitemap_pages:
                try:
                    sp_norm = normalize_url(sp_url)
                except ValueError:
                    continue
                if sp_norm not in visited and url_matches_filters(sp_norm, inc, exc):
                    visited.add(sp_norm)
                    queue.append((sp_norm, 0))
        else:
            if norm not in visited:
                visited.add(norm)
                queue.append((norm, 0))

    emitted = 0
    stop_requested = False
    semaphore = asyncio.Semaphore(max(1, max_concurrency))

    async def process_page(url: str, depth: int) -> tuple[dict[str, Any] | None, list[str]]:
        async with semaphore:
            try:
                response = await client.get(url, follow_redirects=True)
            except Exception as exc_err:
                if logger:
                    logger.debug("Request failed for %s: %s", url, exc_err)
                return None, []

            content_type = (response.headers.get("content-type") or "").lower()
            if response.status_code >= 400 or "html" not in content_type:
                return None, []

            final_url = str(response.url)
            markdown, meta = html_to_markdown(
                response.text,
                base_url=final_url,
                strip_boilerplate=strip_boilerplate,
            )
            if not markdown:
                return None, []

            chunks = chunk_markdown(markdown, chunk_size_chars)
            next_links: list[str] = []
            if depth < max_depth:
                next_links = extract_same_host_links(response.text, final_url, inc, exc)

            item: dict[str, Any] = {
                "url": final_url,
                "depth": depth,
                "statusCode": response.status_code,
                **meta,
                "markdown": markdown,
                "chunksCount": len(chunks),
            }
            if chunk_size_chars > 0:
                item["chunks"] = chunks

            return item, next_links

    while queue and emitted < max_pages and not stop_requested:
        batch_size = min(max_concurrency, max_pages - emitted, len(queue))
        batch_targets = [queue.popleft() for _ in range(batch_size)]

        results = await asyncio.gather(
            *(process_page(url, depth) for url, depth in batch_targets)
        )

        for ( _, depth), (item, discovered_links) in zip(batch_targets, results):
            if stop_requested or emitted >= max_pages:
                break

            if item:
                emitted += 1
                if on_item:
                    should_stop = await on_item(item)
                    if should_stop:
                        stop_requested = True
                        break

            for link in discovered_links:
                if link not in visited and len(visited) < max_pages * 4:
                    visited.add(link)
                    queue.append((link, depth + 1))

    return emitted
