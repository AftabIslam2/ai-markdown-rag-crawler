# AI-Ready Web-to-Markdown & RAG Crawler

Fast, lightweight Apify Actor that crawls websites or XML sitemaps, strips navigation/ads/boilerplate, and outputs clean **LLM-ready Markdown**, token estimates, and optional **RAG text chunks** for AI agents, LangChain, LlamaIndex, Pinecone, n8n, Make, and MCP workflows.

## Key Features

- **Clean LLM-Ready Markdown:** Preserves headings (`#`–`######`), code blocks, inline code, lists, links, blockquotes, and GitHub-style Markdown tables.
- **Boilerplate Removal:** Automatically strips `<nav>`, `<footer>`, `<aside>`, scripts, cookie banners, and UI noise so you don't waste LLM tokens.
- **Sitemap & Depth Crawling:** Accepts direct page URLs or `sitemap.xml` URLs (including sitemap indexes) with configurable `maxCrawlDepth`, `includePaths`, and `excludePaths`.
- **Optional RAG Chunking:** Set `chunkSizeChars` (e.g. `1500`) to automatically split each page along paragraph boundaries into ready-to-embed `chunks`.
- **Token & Word Metrics:** Returns `wordCount`, `estimatedTokens`, `headingsCount`, `canonicalUrl`, and `language` per page.

## Input Example

```json
{
  "startUrls": [
    "https://docs.apify.com/academy/web-scraping-for-beginners"
  ],
  "maxPages": 25,
  "maxCrawlDepth": 1,
  "stripBoilerplate": true,
  "includePaths": [],
  "excludePaths": ["/login", "/signup", "/cart"],
  "chunkSizeChars": 1500,
  "maxConcurrency": 5
}
```

## Output Example

```json
{
  "url": "https://docs.example.com/guide",
  "depth": 0,
  "statusCode": 200,
  "title": "API Guide",
  "metaDescription": "Learn how to integrate our API.",
  "canonicalUrl": "https://docs.example.com/guide",
  "language": "en",
  "headingsCount": 1,
  "wordCount": 24,
  "estimatedTokens": 38,
  "markdown": "# Getting Started\n\nInstall the **SDK** with `pip install apify`.",
  "chunksCount": 1,
  "chunks": [
    "# Getting Started\n\nInstall the **SDK** with `pip install apify`."
  ]
}
```

## Use Cases

- **RAG & Knowledge Base Ingestion:** Feed clean documentation pages directly into vector databases (Pinecone, Qdrant, Chroma, Supabase pgvector).
- **AI Agents & MCP Workflows:** Give Claude, Cursor, LangChain, or n8n AI agents fast, token-efficient web context.
- **Content Archiving & Competitor Docs Monitoring:** Track changes across product documentation or blogs in clean Markdown.
