"""Apify Actor entrypoint for AI-Ready Web-to-Markdown & RAG Crawler."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from apify import Actor

from src.crawler import DEFAULT_HEADERS, crawl_to_markdown

CHARGE_EVENT_NAME = "page-crawled"


async def main() -> None:
    """Run the AI-Ready Web-to-Markdown & RAG Crawler Actor."""
    async with Actor:
        actor_input = await Actor.get_input() or {}

        start_urls: list[str] = actor_input.get("startUrls") or []
        if not start_urls:
            raise ValueError("Input 'startUrls' must contain at least one URL.")

        max_pages: int = int(actor_input.get("maxPages", 25))
        max_depth: int = int(actor_input.get("maxCrawlDepth", 1))
        strip_boilerplate: bool = bool(actor_input.get("stripBoilerplate", True))
        include_paths: list[str] = actor_input.get("includePaths") or []
        exclude_paths: list[str] = actor_input.get("excludePaths") or []
        chunk_size_chars: int = int(actor_input.get("chunkSizeChars", 0))
        max_concurrency: int = max(1, int(actor_input.get("maxConcurrency", 5)))

        proxy_url: str | None = None
        proxy_input = actor_input.get("proxyConfiguration") or {}
        if proxy_input.get("useApifyProxy") or proxy_input.get("proxyUrls"):
            proxy_config = await Actor.create_proxy_configuration(
                actor_proxy_input=proxy_input
            )
            if proxy_config:
                proxy_url = await proxy_config.new_url()

        total_pushed = 0

        async def handle_item(item: dict[str, Any]) -> bool:
            """Push crawled Markdown item to dataset and charge per page."""
            nonlocal total_pushed
            charge_result = await Actor.push_data(
                [item],
                charged_event_name=CHARGE_EVENT_NAME,
            )
            total_pushed += 1

            if getattr(charge_result, "event_charge_limit_reached", False):
                Actor.log.info(
                    "Max cost limit reached after %d pages. Stopping early.",
                    total_pushed,
                )
                return True
            return False

        async with httpx.AsyncClient(
            headers=DEFAULT_HEADERS,
            proxy=proxy_url,
            timeout=httpx.Timeout(20.0, connect=10.0),
        ) as client:
            await crawl_to_markdown(
                client,
                start_urls,
                max_pages=max_pages,
                max_depth=max_depth,
                strip_boilerplate=strip_boilerplate,
                include_paths=include_paths,
                exclude_paths=exclude_paths,
                chunk_size_chars=chunk_size_chars,
                max_concurrency=max_concurrency,
                on_item=handle_item,
                logger=Actor.log,
            )

        Actor.log.info("Crawl complete. Total Markdown pages saved: %d", total_pushed)


if __name__ == "__main__":
    asyncio.run(main())
