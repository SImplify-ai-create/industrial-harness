"""构建期爬虫：抓取公开资料 → 清洗为纯文本 → 落盘 knowledge_base/corpus。

只在开发/打包阶段运行，比赛中不会执行（镜像内只读 corpus/，容器不允许联网）。
零第三方依赖：urllib + html.parser + xml.etree。

用法：
    python tools/crawl_knowledge.py                # 全量采集
    python tools/crawl_knowledge.py --only a-uci-gas-drift
    python tools/crawl_knowledge.py --list
"""
from __future__ import annotations

import argparse
import hashlib
import html as html_lib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "knowledge_base"
USER_AGENT = "Mozilla/5.0 (compatible; contest-knowledge-builder/1.0)"

_SKIP_TAGS = {
    "script", "style", "noscript", "head", "nav", "footer", "svg", "iframe",
    "form", "button", "select", "option", "template",
}
_BLOCK_TAGS = {
    "p", "div", "section", "article", "li", "tr", "br", "h1", "h2", "h3",
    "h4", "h5", "h6", "table", "blockquote", "pre", "td", "th", "dt", "dd",
}


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP_TAGS:
            self._skip += 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS and self._skip:
            self._skip -= 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)

    def text(self) -> str:
        return "".join(self.parts)


def html_to_text(raw: str, min_line_chars: int = 2) -> str:
    parser = _TextExtractor()
    parser.feed(raw)
    parser.close()
    return _clean(html_lib.unescape(parser.text()), min_line_chars)


_JS_HINT = re.compile(r"[{};]\s*[a-zA-Z_]+\s*[:=]")


def _clean(text: str, min_line_chars: int = 2) -> str:
    lines: list[str] = []
    for line in text.splitlines():
        line = re.sub(r"[ \t\u00a0]+", " ", line).strip()
        if len(line) < max(2, min_line_chars):
            continue
        if len(line) > 4000:
            line = line[:4000]
        if _JS_HINT.search(line) and len(re.findall(r"[{};]", line)) > 4:
            continue
        if line in lines[-1:]:
            continue
        lines.append(line)
    return "\n".join(lines)


def _fetch(url: str, timeout: float, retries: int = 2) -> bytes:
    last: Exception | None = None
    for attempt in range(retries + 1):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status != 200:
                    raise RuntimeError("HTTP %s" % response.status)
                return response.read()
        except Exception as exc:  # 网络错误统一重试
            last = exc
            time.sleep(1.0 + attempt)
    raise RuntimeError("抓取失败: %s (%s)" % (url, last))


def crawl_html(source: dict, timeout: float) -> tuple[str, list[str]]:
    raw = _fetch(source["url"], timeout)
    text = html_to_text(
        raw.decode("utf-8", errors="replace"), int(source.get("min_line_chars", 2))
    )
    limit = int(source.get("max_chars", 20000))
    return text[:limit], [source["url"]]


def crawl_arxiv(source: dict, timeout: float) -> tuple[str, list[str]]:
    query = urllib.parse.quote(source["query"], safe=":")
    count = int(source.get("max_results", 5))
    url = (
        "http://export.arxiv.org/api/query?search_query=%s&start=0&max_results=%d"
        % (query, count)
    )
    raw = _fetch(url, timeout)
    root = ET.fromstring(raw)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    blocks: list[str] = []
    urls: list[str] = []
    for entry in root.findall("atom:entry", ns):
        title = _one_line(entry.findtext("atom:title", default="", namespaces=ns))
        published = _one_line(entry.findtext("atom:published", default="", namespaces=ns))
        link = _one_line(entry.findtext("atom:id", default="", namespaces=ns))
        summary = _one_line(entry.findtext("atom:summary", default="", namespaces=ns))
        if not title or not summary:
            continue
        blocks.append("## %s (%s)\n%s\n来源: %s\n%s" % (title, published[:10], summary, link, "-" * 40))
        if link:
            urls.append(link)
    return "\n\n".join(blocks), urls or [url]


def _one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建期知识采集器")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--only", action="append", default=None, help="只采集指定 id，可重复")
    parser.add_argument("--delay", type=float, default=1.5, help="请求间隔秒数")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)

    out = Path(args.out)
    corpus = out / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    spec = json.loads((out / "sources.json").read_text(encoding="utf-8"))
    sources = spec.get("sources", [])
    if args.list:
        for item in sources:
            print("%-28s %-7s %s" % (item["id"], item.get("task", ""), item.get("url") or item.get("query")))
        return 0

    manifest_path = out / "manifest.json"
    manifest = {"version": 1, "entries": []}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    entries = {item["id"]: item for item in manifest.get("entries", [])}

    failed = 0
    for index, source in enumerate(sources):
        if args.only and source["id"] not in args.only:
            continue
        try:
            if source["kind"] == "arxiv":
                text, urls = crawl_arxiv(source, args.timeout)
            elif source["kind"] == "html":
                text, urls = crawl_html(source, args.timeout)
            else:
                raise ValueError("未知 kind: %s" % source["kind"])
            if len(text.strip()) < 200:
                raise ValueError("清洗后正文过短，可能是反爬或页面结构变化")
            raw = text.encode("utf-8")
            (corpus / (source["id"] + ".txt")).write_bytes(raw)
            entries[source["id"]] = {
                "id": source["id"],
                "task": source.get("task", ""),
                "title": source.get("title", source["id"]),
                "kind": source["kind"],
                "urls": urls,
                "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "bytes": len(raw),
                "chars": len(text),
                "sha256": _sha256(raw),
            }
            print("OK   %-28s %7d 字节  %s" % (source["id"], len(raw), source.get("title", "")))
        except Exception as exc:
            failed += 1
            print("FAIL %-28s %s" % (source["id"], exc), file=sys.stderr)
        time.sleep(max(0.0, args.delay))

    manifest["entries"] = sorted(entries.values(), key=lambda item: item["id"])
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("manifest: %s (%d 条)" % (manifest_path, len(manifest["entries"])))
    return 1 if failed and not args.only else 0


if __name__ == "__main__":
    raise SystemExit(main())
