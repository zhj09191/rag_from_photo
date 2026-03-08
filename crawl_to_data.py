from __future__ import annotations

import argparse
import re
import time
from collections import deque
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlparse

import requests
from bs4 import BeautifulSoup


def normalize_ws(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", text)).strip()


def safe_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("_") or "page"


def extract_text_and_links(html: str, base_url: str) -> tuple[str, str, list[str]]:
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()

    title = (soup.title.string or "").strip() if soup.title else ""
    body_text = soup.get_text("\n")
    text = normalize_ws(body_text)

    links: list[str] = []
    for a in soup.select("a[href]"):
        href = a.get("href", "").strip()
        if not href:
            continue
        url = urldefrag(urljoin(base_url, href)).url
        if url.startswith("http://") or url.startswith("https://"):
            links.append(url)

    return title, text, links


def should_keep(url: str, root_domain: str, same_domain_only: bool) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False
    if not same_domain_only:
        return True
    return parsed.netloc == root_domain


def save_page(output_dir: Path, url: str, title: str, text: str) -> Path:
    parsed = urlparse(url)
    domain = safe_name(parsed.netloc)
    path_part = safe_name(parsed.path.strip("/") or "index")
    stem = f"{domain}__{path_part}"
    if parsed.query:
        stem += "__" + safe_name(parsed.query)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{stem}.txt"
    payload = f"URL: {url}\nTITLE: {title}\n\n{text}\n"
    out_file.write_text(payload, encoding="utf-8")
    return out_file


def crawl(
    seeds: list[str],
    output_dir: Path,
    recursive: bool,
    max_pages: int,
    max_depth: int,
    delay_sec: float,
    timeout_sec: int,
    same_domain_only: bool,
    verify: bool | str,
) -> list[Path]:
    if not seeds:
        return []

    root_domain = urlparse(seeds[0]).netloc
    queue = deque((u, 0) for u in seeds)
    visited: set[str] = set()
    saved: list[Path] = []

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "rag-crawler/1.0 (+local-rag-project)",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        }
    )

    while queue and len(saved) < max_pages:
        url, depth = queue.popleft()
        if url in visited:
            continue
        visited.add(url)

        if not should_keep(url, root_domain, same_domain_only):
            continue

        try:
            resp = session.get(url, timeout=timeout_sec, verify=verify)
            resp.raise_for_status()
        except Exception as exc:
            print(f"[skip] {url} ({exc})")
            continue

        title, text, links = extract_text_and_links(resp.text, url)
        if not text:
            print(f"[skip] {url} (empty text)")
            continue

        out = save_page(output_dir, url, title, text)
        saved.append(out)
        print(f"[saved {len(saved)}] {url} -> {out.name}")

        if recursive and depth < max_depth:
            for nxt in links:
                if nxt not in visited:
                    queue.append((nxt, depth + 1))

        if delay_sec > 0:
            time.sleep(delay_sec)

    return saved


def load_seed_urls(urls: list[str], urls_file: str) -> list[str]:
    seed = [u.strip() for u in urls if u.strip()]
    if urls_file:
        file_urls = Path(urls_file).read_text(encoding="utf-8").splitlines()
        seed.extend([u.strip() for u in file_urls if u.strip() and not u.strip().startswith("#")])
    # Keep order + dedupe
    return list(dict.fromkeys(seed))


def main() -> None:
    parser = argparse.ArgumentParser(description="Crawl web pages and save clean text to data/")
    parser.add_argument("--url", action="append", default=[], help="Seed URL. Repeatable.")
    parser.add_argument("--urls_file", default="", help="Optional txt file with one URL per line.")
    parser.add_argument("--output_dir", default="data/web_crawl", help="Output directory for crawled txt.")
    parser.add_argument("--recursive", action="store_true", help="Enable recursive crawling.")
    parser.add_argument("--max_pages", type=int, default=20, help="Max pages to save.")
    parser.add_argument("--max_depth", type=int, default=1, help="Max BFS depth when recursive.")
    parser.add_argument("--delay_sec", type=float, default=0.8, help="Delay between requests.")
    parser.add_argument("--timeout_sec", type=int, default=15, help="HTTP timeout seconds.")
    parser.add_argument("--allow_cross_domain", action="store_true", help="Allow links to other domains.")
    parser.add_argument("--insecure", action="store_true", help="Disable TLS certificate verification (not recommended).")
    parser.add_argument("--ca_bundle", default="", help="Path to CA bundle .pem for TLS verification.")
    args = parser.parse_args()

    seeds = load_seed_urls(args.url, args.urls_file)
    if not seeds:
        raise SystemExit("No seed URL provided. Use --url or --urls_file.")

    verify: bool | str = True
    if args.insecure:
        verify = False
        print("[warn] TLS verification disabled by --insecure")
    elif args.ca_bundle:
        verify = args.ca_bundle

    saved = crawl(
        seeds=seeds,
        output_dir=Path(args.output_dir),
        recursive=args.recursive,
        max_pages=args.max_pages,
        max_depth=args.max_depth,
        delay_sec=args.delay_sec,
        timeout_sec=args.timeout_sec,
        same_domain_only=not args.allow_cross_domain,
        verify=verify,
    )
    print(f"Done. Saved {len(saved)} page(s) into {args.output_dir}")


if __name__ == "__main__":
    main()
