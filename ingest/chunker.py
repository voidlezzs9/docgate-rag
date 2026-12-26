from __future__ import annotations

import html
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_TOKEN_RE = re.compile(r"\S+")
_LANG_CLASS_RE = re.compile(r"(?:language|lang|highlight)-([A-Za-z0-9_+#.-]+)")


@dataclass(frozen=True)
class DocumentChunk:
    doc_id: str
    source_url: str
    framework: str
    engine_version: str
    section_path: str
    has_code: bool
    content: str
    token_count: int


@dataclass(frozen=True)
class _Block:
    kind: str  # "heading" | "code" | "text"
    text: str
    level: int = 0


def estimate_tokens(text: str) -> int:
    """Fast, offline token approximation (~1.3 tokens per whitespace-delimited word)."""
    words = len(_TOKEN_RE.findall(text))
    return max(1, round(words * 1.3)) if words else 0


def _strip_frontmatter(markdown: str) -> tuple[dict[str, str], str]:
    """Parse simple key: value YAML frontmatter if present at the top of a Markdown doc."""
    if not markdown.startswith("---"):
        return {}, markdown
    lines = markdown.splitlines()
    if len(lines) < 3 or lines[0].strip() != "---":
        return {}, markdown
    meta: dict[str, str] = {}
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
        if ":" in lines[idx]:
            key, value = lines[idx].split(":", 1)
            meta[key.strip()] = value.strip().strip('"').strip("'")
    if end_idx is None:
        return {}, markdown
    body = "\n".join(lines[end_idx + 1 :])
    return meta, body


class _HTMLToMarkdownParser(HTMLParser):
    """Lightweight stdlib HTML -> Markdown converter preserving <pre><code> fences."""

    _SKIP_TAGS = {"script", "style", "nav", "footer", "noscript", "svg"}
    _BLOCK_TAGS = {"p", "div", "section", "article", "blockquote", "tr", "br"}
    _HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0
        self._in_pre = False
        self._in_code = False
        self._pre_lang = ""
        self._pre_buffer: list[str] = []
        self._heading_level = 0
        self._heading_buffer: list[str] = []
        self._has_main = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}

        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        if tag in self._HEADING_TAGS:
            self._heading_level = self._HEADING_TAGS[tag]
            self._heading_buffer = []
            return

        if tag == "pre":
            self._in_pre = True
            self._pre_buffer = []
            self._pre_lang = _extract_lang(attr_map.get("class", ""))
            return

        if tag == "code":
            if self._in_pre:
                if not self._pre_lang:
                    self._pre_lang = _extract_lang(attr_map.get("class", ""))
            else:
                self._in_code = True
                self._append_text("`")
            return

        if tag == "li":
            self._ensure_newline()
            self._parts.append("- ")
        elif tag in self._BLOCK_TAGS:
            self._ensure_blank_line()

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return

        if tag in self._HEADING_TAGS and self._heading_level:
            title = " ".join("".join(self._heading_buffer).split())
            if title:
                self._ensure_blank_line()
                self._parts.append(f"{'#' * self._heading_level} {title}\n\n")
            self._heading_level = 0
            self._heading_buffer = []
            return

        if tag == "pre" and self._in_pre:
            code_text = "".join(self._pre_buffer).strip("\r\n")
            fence = _choose_fence(code_text)
            self._ensure_blank_line()
            self._parts.append(f"{fence}{self._pre_lang}\n{code_text}\n{fence}\n\n")
            self._in_pre = False
            self._pre_lang = ""
            self._pre_buffer = []
            return

        if tag == "code" and not self._in_pre and self._in_code:
            self._in_code = False
            self._append_text("`")
            return

        if tag == "li":
            self._ensure_newline()
        elif tag in self._BLOCK_TAGS:
            self._ensure_blank_line()

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_pre:
            self._pre_buffer.append(data)
        elif self._heading_level:
            self._heading_buffer.append(data)
        else:
            self._append_text(data)

    def _append_text(self, text: str) -> None:
        if not text:
            return
        self._parts.append(text)

    def _ensure_newline(self) -> None:
        if self._parts and not self._parts[-1].endswith("\n"):
            self._parts.append("\n")

    def _ensure_blank_line(self) -> None:
        joined = "".join(self._parts[-2:])
        if self._parts and not joined.endswith("\n\n"):
            if joined.endswith("\n"):
                self._parts.append("\n")
            else:
                self._parts.append("\n\n")

    def get_markdown(self) -> str:
        raw = html.unescape("".join(self._parts))
        return re.sub(r"\n{3,}", "\n\n", raw).strip()


def _extract_lang(css_class: str) -> str:
    match = _LANG_CLASS_RE.search(css_class)
    return match.group(1).lower() if match else ""


def _choose_fence(code: str) -> str:
    """Pick a backtick fence strictly longer than any backtick run inside code."""
    runs = re.findall(r"`+", code)
    max_len = max((len(r) for r in runs), default=2)
    return "`" * max(3, max_len + 1)


def html_to_markdown(html_text: str) -> str:
    """Convert an HTML documentation page into Markdown while keeping code blocks fenced."""
    # Prefer <main> or <article> body if present to reduce boilerplate noise.
    article_match = re.search(
        r"<(main|article)\b[^>]*>(.*?)</\1>",
        html_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    target = article_match.group(2) if article_match else html_text
    parser = _HTMLToMarkdownParser()
    parser.feed(target)
    parser.close()
    return parser.get_markdown()


def _parse_markdown_blocks(markdown: str) -> list[_Block]:
    """Split Markdown into atomic heading, paragraph, and fenced-code blocks."""
    lines = markdown.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[_Block] = []
    text_buf: list[str] = []
    code_buf: list[str] = []
    in_code = False
    fence_char = ""
    fence_len = 0

    def flush_text() -> None:
        nonlocal text_buf
        paragraph = "\n".join(text_buf).strip()
        if paragraph:
            blocks.append(_Block(kind="text", text=paragraph))
        text_buf = []

    for line in lines:
        if in_code:
            code_buf.append(line)
            close_re = rf"^ {{0,3}}{re.escape(fence_char)}{{{fence_len},}}\s*$"
            if re.match(close_re, line):
                blocks.append(_Block(kind="code", text="\n".join(code_buf)))
                code_buf = []
                in_code = False
                fence_char = ""
                fence_len = 0
            continue

        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match:
            flush_text()
            fence = fence_match.group(1)
            fence_char = fence[0]
            fence_len = len(fence)
            in_code = True
            code_buf = [line]
            continue

        heading_match = _HEADING_RE.match(line)
        if heading_match:
            flush_text()
            blocks.append(
                _Block(
                    kind="heading",
                    level=len(heading_match.group(1)),
                    text=heading_match.group(2).strip(),
                )
            )
            continue

        if not line.strip():
            flush_text()
        else:
            text_buf.append(line)

    if in_code and code_buf:
        # Unclosed fence: keep intact rather than dropping or splitting.
        blocks.append(_Block(kind="code", text="\n".join(code_buf)))
    else:
        flush_text()

    return blocks


def _split_long_text(text: str, max_tokens: int) -> list[str]:
    """Split an oversized non-code text block along sentence boundaries."""
    if estimate_tokens(text) <= max_tokens:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) == 1:
        return [text]
    parts: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for sentence in sentences:
        s_tokens = estimate_tokens(sentence)
        if current and current_tokens + s_tokens > max_tokens:
            parts.append(" ".join(current))
            current = [sentence]
            current_tokens = s_tokens
        else:
            current.append(sentence)
            current_tokens += s_tokens
    if current:
        parts.append(" ".join(current))
    return parts


def chunk_document(
    text: str,
    *,
    doc_id: str,
    source_url: str,
    framework: str,
    engine_version: str,
    file_format: str = "markdown",
    max_tokens: int = 450,
    default_section: str = "Overview",
) -> list[DocumentChunk]:
    """Chunk Markdown or HTML documentation without ever splitting fenced code blocks."""
    fmt = file_format.lower()
    frontmatter: dict[str, str] = {}
    if fmt in {"html", "htm"}:
        markdown = html_to_markdown(text)
    else:
        frontmatter, markdown = _strip_frontmatter(text)

    effective_doc_id = frontmatter.get("doc_id", doc_id)
    effective_source_url = frontmatter.get("source_url", source_url)
    effective_framework = frontmatter.get("framework", framework)
    effective_version = frontmatter.get("engine_version", engine_version)

    blocks = _parse_markdown_blocks(markdown)
    heading_stack: list[tuple[int, str]] = []
    chunks: list[DocumentChunk] = []

    buf: list[str] = []
    buf_tokens = 0
    buf_has_code = False

    def current_section() -> str:
        if not heading_stack:
            return default_section
        return " > ".join(title for _, title in heading_stack)

    def flush_chunk() -> None:
        nonlocal buf, buf_tokens, buf_has_code
        content = "\n\n".join(buf).strip()
        if content:
            chunks.append(
                DocumentChunk(
                    doc_id=effective_doc_id,
                    source_url=effective_source_url,
                    framework=effective_framework,
                    engine_version=effective_version,
                    section_path=current_section(),
                    has_code=buf_has_code,
                    content=content,
                    token_count=estimate_tokens(content),
                )
            )
        buf = []
        buf_tokens = 0
        buf_has_code = False

    for block in blocks:
        if block.kind == "heading":
            flush_chunk()
            while heading_stack and heading_stack[-1][0] >= block.level:
                heading_stack.pop()
            heading_stack.append((block.level, block.text))
            continue

        if block.kind == "code":
            code_tokens = estimate_tokens(block.text)
            # Never split a fenced code block. If adding it overflows, flush first;
            # if the code block alone exceeds max_tokens, emit it intact on its own.
            if buf and buf_tokens + code_tokens > max_tokens:
                flush_chunk()
            buf.append(block.text)
            buf_tokens += code_tokens
            buf_has_code = True
            if buf_tokens >= max_tokens:
                flush_chunk()
            continue

        # Regular text block: split only if this non-code block alone exceeds max_tokens.
        for piece in _split_long_text(block.text, max_tokens):
            p_tokens = estimate_tokens(piece)
            if buf and buf_tokens + p_tokens > max_tokens:
                flush_chunk()
            buf.append(piece)
            buf_tokens += p_tokens

    flush_chunk()
    return chunks


def chunk_file(
    path: str | Path,
    *,
    framework: str,
    engine_version: str,
    source_url: str,
    doc_id: str | None = None,
    max_tokens: int = 450,
) -> list[DocumentChunk]:
    """Read a Markdown or HTML file from disk and return code-safe DocumentChunks."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    file_format = "html" if suffix in {".html", ".htm"} else "markdown"
    raw = file_path.read_text(encoding="utf-8")
    return chunk_document(
        raw,
        doc_id=doc_id or file_path.stem,
        source_url=source_url,
        framework=framework,
        engine_version=engine_version,
        file_format=file_format,
        max_tokens=max_tokens,
    )
