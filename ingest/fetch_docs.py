from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ingest.chunker import html_to_markdown  # noqa: E402

USER_AGENT = "DocGate-RAG/0.1 (official-docs-fetcher)"
GODOT_VERSION = "4.8"
BLENDER_VERSION = "5.1"
FASTAPI_VERSION = "0.168"

GODOT_PRIORITY_PREFIXES = (
    "getting_started/step_by_step/",
    "tutorials/shaders/",
    "tutorials/scripting/gdscript/",
    "tutorials/physics/",
    "tutorials/animation/",
    "tutorials/ui/",
    "tutorials/networking/",
    "tutorials/export/",
    "tutorials/best_practices/",
    "tutorials/2d/",
    "tutorials/3d/",
    "tutorials/rendering/",
)

GODOT_CORE_CLASSES = {
    "class_node.rst",
    "class_node2d.rst",
    "class_node3d.rst",
    "class_characterbody2d.rst",
    "class_characterbody3d.rst",
    "class_rigidbody2d.rst",
    "class_rigidbody3d.rst",
    "class_area2d.rst",
    "class_area3d.rst",
    "class_raycast2d.rst",
    "class_raycast3d.rst",
    "class_physicsdirectspacestate3d.rst",
    "class_shadermaterial.rst",
    "class_standardmaterial3d.rst",
    "class_canvasitem.rst",
    "class_control.rst",
    "class_boxcontainer.rst",
    "class_tilemaplayer.rst",
    "class_tileset.rst",
    "class_tween.rst",
    "class_animationplayer.rst",
    "class_animationtree.rst",
    "class_resource.rst",
    "class_signal.rst",
    "class_callable.rst",
    "class_multiplayerspawner.rst",
    "class_multiplayersynchronizer.rst",
    "class_enetmultiplayerpeer.rst",
    "class_camera2d.rst",
    "class_camera3d.rst",
    "class_worldenvironment.rst",
    "class_light3d.rst",
    "class_sprite2d.rst",
    "class_animatedsprite2d.rst",
    "class_audiostreamplayer.rst",
    "class_scenetree.rst",
    "class_packedscene.rst",
    "class_timer.rst",
    "class_input.rst",
    "class_inputmap.rst",
    "class_fileaccess.rst",
    "class_json.rst",
    "class_httprequest.rst",
    "class_window.rst",
    "class_viewport.rst",
}

BLENDER_CORE_TYPES = (
    "Object",
    "Mesh",
    "Material",
    "ShaderNodeBsdfPrincipled",
    "ShaderNodeTexImage",
    "ShaderNodeNormalMap",
    "Modifier",
    "SubsurfModifier",
    "MirrorModifier",
    "BevelModifier",
    "NodesModifier",
    "Armature",
    "PoseBone",
    "Action",
    "Scene",
    "Collection",
    "Camera",
    "Light",
    "Image",
    "VertexGroup",
    "Key",
    "Curve",
    "NodeTree",
    "ViewLayer",
    "RenderSettings",
    "Depsgraph",
    "Context",
    "BlendData",
    "Operator",
    "Panel",
    "PropertyGroup",
    "AddonPreferences",
)

_RST_UNDERLINE_CHARS = set("=-~^`'\"+#*:")
_HEADERLINK_RE = re.compile(r'<a[^>]*class="[^"]*headerlink[^"]*"[^>]*>.*?</a>', re.S | re.I)
_DETAILS_AI_RE = re.compile(r"<details>\s*<summary>\s*AI coding agents\s*</summary>.*?</details>", re.S | re.I)
_LINENO_RE = re.compile(r'<span[^>]*class="[^"]*linenos[^"]*"[^>]*>.*?</span>', re.S | re.I)
_HIGHLIGHT_LANG_RE = re.compile(
    r'<div[^>]*class="[^"]*language-([A-Za-z0-9_+#.-]+)[^"]*highlight[^"]*"[^>]*>\s*<pre>',
    re.S | re.I,
)
_RST_DIRECTIVE_SKIP = {
    "toctree",
    "image",
    "figure",
    "rst-class",
    "highlight",
    "index",
    "meta",
    "include",
    "only",
    "raw",
}
_RST_ADMONITIONS = {"note", "warning", "tip", "important", "seealso", "caution", "attention"}
_RST_ROLE_RE = re.compile(r":[A-Za-z0-9_:-]+:`([^`]+)`")
_RST_LINK_TARGET_RE = re.compile(r"\s*<[^>]+>\s*$")


@dataclass(frozen=True)
class FetchTarget:
    framework: str
    engine_version: str
    doc_id: str
    fetch_url: str
    source_url: str
    fmt: str  # "html" | "rst"
    rel_name: str


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("_").lower()
    return slug[:120] or "page"


def _strip_doc_html_noise(html_text: str) -> str:
    cleaned = _HEADERLINK_RE.sub("", html_text)
    cleaned = _DETAILS_AI_RE.sub("", cleaned)
    cleaned = _LINENO_RE.sub("", cleaned)
    cleaned = _HIGHLIGHT_LANG_RE.sub(r'<pre class="language-\1">', cleaned)
    return cleaned


def _clean_rst_inline(text: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        inner = _RST_LINK_TARGET_RE.sub("", match.group(1)).strip()
        return f"`{inner}`"

    text = _RST_ROLE_RE.sub(_repl, text)
    text = text.replace("``", "`")
    return text


def rst_to_markdown(rst_text: str) -> str:
    """Convert reStructuredText into clean Markdown preserving code blocks and headings."""
    lines = rst_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[str] = []
    heading_levels: dict[str, int] = {}
    i = 0
    n = len(lines)

    def _get_level(char: str) -> int:
        if char not in heading_levels:
            heading_levels[char] = min(len(heading_levels) + 1, 6)
        return heading_levels[char]

    def _consume_indented_block(start: int, base_indent: int = 0) -> tuple[list[str], int]:
        block: list[str] = []
        j = start
        while j < n and not lines[j].strip():
            j += 1
        if j >= n:
            return [], j
        first_indent = len(lines[j]) - len(lines[j].lstrip())
        if first_indent <= base_indent:
            return [], start
        while j < n:
            line = lines[j]
            if not line.strip():
                # Peek ahead to see if indentation resumes
                k = j + 1
                while k < n and not lines[k].strip():
                    k += 1
                if k < n and (len(lines[k]) - len(lines[k].lstrip())) >= first_indent:
                    block.append("")
                    j += 1
                    continue
                break
            cur_indent = len(line) - len(line.lstrip())
            if cur_indent < first_indent:
                break
            block.append(line[first_indent:])
            j += 1
        while block and not block[-1].strip():
            block.pop()
        return block, j

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Skip RST labels & comments
        if re.match(r"^\.\.\s+_[^:]+:\s*$", stripped):
            i += 1
            continue
        if stripped.startswith("|") and stripped.endswith("|") and ("replace::" in stripped):
            i += 1
            continue

        # Directives
        dir_match = re.match(r"^(\s*)\.\.\s+([a-zA-Z0-9_-]+)::(.*)$", line)
        if dir_match:
            base_indent = len(dir_match.group(1))
            name = dir_match.group(2).lower()
            arg = dir_match.group(3).strip()

            if name in {"code-block", "code", "sourcecode"}:
                lang = arg.split()[0].lower() if arg else ""
                # Skip directive options like :caption:
                j = i + 1
                while j < n and lines[j].lstrip().startswith(":") and (len(lines[j]) - len(lines[j].lstrip())) > base_indent:
                    j += 1
                block, next_i = _consume_indented_block(j, base_indent)
                if block:
                    fence = "```"
                    if any("```" in b for b in block):
                        fence = "````"
                    out.append("")
                    out.append(f"{fence}{lang}")
                    out.extend(block)
                    out.append(fence)
                    out.append("")
                i = next_i
                continue

            if name in _RST_DIRECTIVE_SKIP:
                j = i + 1
                while j < n and lines[j].lstrip().startswith(":") and (len(lines[j]) - len(lines[j].lstrip())) > base_indent:
                    j += 1
                _, next_i = _consume_indented_block(j, base_indent)
                i = next_i
                continue

            if name in _RST_ADMONITIONS:
                block, next_i = _consume_indented_block(i + 1, base_indent)
                if block:
                    out.append("")
                    out.append(f"**{name.capitalize()}:** {_clean_rst_inline(' '.join(b.strip() for b in block if b.strip()))}")
                    out.append("")
                i = next_i
                continue

            # Generic directive: skip indented body
            if arg:
                out.append(_clean_rst_inline(arg))
            _, next_i = _consume_indented_block(i + 1, base_indent)
            i = next_i
            continue

        # Standalone literal block marker `::`
        if stripped.endswith("::") and not stripped.startswith(".."):
            prefix = stripped[:-2].rstrip()
            if prefix:
                out.append(_clean_rst_inline(prefix + ":"))
            base_indent = len(line) - len(line.lstrip())
            block, next_i = _consume_indented_block(i + 1, base_indent)
            if block:
                fence = "````" if any("```" in b for b in block) else "```"
                out.append("")
                out.append(fence)
                out.extend(block)
                out.append(fence)
                out.append("")
            i = next_i
            continue

        # Underlined headings (skip overline tables/banners handled separately)
        if (
            stripped
            and i + 1 < n
            and len(lines[i + 1].strip()) >= min(3, len(stripped))
            and set(lines[i + 1].strip()) <= _RST_UNDERLINE_CHARS
            and len(set(lines[i + 1].strip())) == 1
            and not stripped.startswith("..")
            and not stripped.startswith("+")
        ):
            underline_char = lines[i + 1].strip()[0]
            level = _get_level(underline_char)
            title = _clean_rst_inline(stripped)
            out.append("")
            out.append(f"{'#' * level} {title}")
            out.append("")
            i += 2
            continue

        # Skip directive metadata lines like :github_url: ...
        if re.match(r"^:[a-zA-Z0-9_-]+:\s+", stripped):
            i += 1
            continue

        out.append(_clean_rst_inline(line))
        i += 1

    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _cap_on_block_boundary(markdown: str, max_chars: int = 22_000) -> str:
    """Cap oversized generated reference pages without cutting inside a fenced code block."""
    if len(markdown) <= max_chars:
        return markdown
    lines = markdown.split("\n")
    kept: list[str] = []
    total = 0
    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in lines:
        if not in_fence:
            m = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
            if m:
                in_fence = True
                fence_char = m.group(1)[0]
                fence_len = len(m.group(1))
        else:
            if re.match(rf"^ {{0,3}}{re.escape(fence_char)}{{{fence_len},}}\s*$", line):
                in_fence = False

        kept.append(line)
        total += len(line) + 1
        if total >= max_chars and not in_fence and not line.strip():
            break
    return "\n".join(kept).strip()


def _with_frontmatter(target: FetchTarget, body_md: str) -> str:
    safe_url = target.source_url.replace('"', "%22")
    return (
        f"---\n"
        f"doc_id: {target.doc_id}\n"
        f"framework: {target.framework}\n"
        f'engine_version: "{target.engine_version}"\n'
        f"source_url: {safe_url}\n"
        f"---\n\n"
        f"{body_md.strip()}\n"
    )


async def discover_godot_targets(client: httpx.AsyncClient, limit: int) -> list[FetchTarget]:
    url = f"https://api.github.com/repos/godotengine/godot-docs/git/trees/{GODOT_VERSION}?recursive=1"
    resp = await client.get(url)
    resp.raise_for_status()
    tree = resp.json().get("tree", [])

    rst_paths = sorted(
        item["path"]
        for item in tree
        if item.get("type") == "blob" and item["path"].endswith(".rst")
    )

    selected: list[str] = []
    seen: set[str] = set()

    # Core classes first
    for path in rst_paths:
        if path.startswith("classes/") and Path(path).name in GODOT_CORE_CLASSES:
            selected.append(path)
            seen.add(path)

    # Priority tutorial sections
    for prefix in GODOT_PRIORITY_PREFIXES:
        for path in rst_paths:
            if path in seen or not path.startswith(prefix):
                continue
            if Path(path).name == "index.rst":
                continue
            selected.append(path)
            seen.add(path)
            if len(selected) >= limit:
                break
        if len(selected) >= limit:
            break

    targets: list[FetchTarget] = []
    for path in selected[:limit]:
        html_path = path[:-4] + ".html"
        stem = _slugify(path[:-4].replace("/", "_"))
        targets.append(
            FetchTarget(
                framework="godot",
                engine_version=GODOT_VERSION,
                doc_id=f"godot-{stem}",
                fetch_url=f"https://raw.githubusercontent.com/godotengine/godot-docs/{GODOT_VERSION}/{path}",
                source_url=f"https://docs.godotengine.org/en/{GODOT_VERSION}/{html_path}",
                fmt="rst",
                rel_name=f"godot/{stem}.md",
            )
        )
    return targets


async def discover_blender_targets(client: httpx.AsyncClient, limit: int) -> list[FetchTarget]:
    base = f"https://docs.blender.org/api/{BLENDER_VERSION}/"
    resp = await client.get(base + "index.html")
    resp.raise_for_status()
    found = sorted(
        set(
            re.findall(
                r'href="((?:bpy|bmesh|mathutils|gpu|info_)[A-Za-z0-9_.]+\.html)"',
                resp.text,
            )
        )
    )

    prioritized: list[str] = []
    for page in found:
        if page in {"bpy.types.html", "bpy.ops.html"}:
            continue
        prioritized.append(page)

    # Prioritize info_*, export/import/object/mesh/armature/anim/material/uv/node ops, bmesh, mathutils
    def _rank(page: str) -> tuple[int, str]:
        if page.startswith("info_"):
            return (0, page)
        if page in {
            "bpy.ops.export_scene.html",
            "bpy.ops.import_scene.html",
            "bpy.ops.wm.html",
            "bpy.ops.object.html",
            "bpy.ops.mesh.html",
            "bpy.ops.armature.html",
            "bpy.ops.uv.html",
            "bpy.ops.material.html",
            "bpy.ops.node.html",
            "bpy.ops.anim.html",
            "bpy.ops.transform.html",
            "bpy.ops.render.html",
            "bpy.context.html",
            "bpy.data.html",
            "bpy.props.html",
            "bpy.utils.html",
        }:
            return (1, page)
        if page.startswith("bmesh"):
            return (2, page)
        if page.startswith("mathutils"):
            return (3, page)
        if page.startswith("bpy.ops."):
            return (4, page)
        return (5, page)

    pages = sorted(prioritized, key=_rank)
    for cls_name in BLENDER_CORE_TYPES:
        page = f"bpy.types.{cls_name}.html"
        if page not in pages:
            pages.insert(min(25, len(pages)), page)

    targets: list[FetchTarget] = []
    for page in pages[:limit]:
        stem = _slugify(page[:-5])
        targets.append(
            FetchTarget(
                framework="blender",
                engine_version=BLENDER_VERSION,
                doc_id=f"blender-{stem}",
                fetch_url=base + page,
                source_url=base + page,
                fmt="html",
                rel_name=f"blender/{stem}.md",
            )
        )
    return targets


async def discover_fastapi_targets(client: httpx.AsyncClient, limit: int) -> list[FetchTarget]:
    resp = await client.get("https://fastapi.tiangolo.com/sitemap.xml")
    resp.raise_for_status()
    locs = re.findall(r"<loc>(https://fastapi\.tiangolo\.com/[^<]+)</loc>", resp.text)

    def _keep(url: str) -> bool:
        path = url.replace("https://fastapi.tiangolo.com/", "")
        if not path or path.startswith(("release-notes", "es/", "fr/", "de/", "zh/", "ja/", "ko/", "pt/", "ru/", "tr/", "uk/", "vi/", "em/", "he/", "hi/", "id/", "it/", "nl/", "pl/", "sv/")):
            return False
        return path.startswith(("tutorial/", "advanced/", "how-to/", "deployment/", "reference/"))

    def _rank(url: str) -> tuple[int, str]:
        path = url.replace("https://fastapi.tiangolo.com/", "")
        if path.startswith("tutorial/"):
            return (0, path)
        if path.startswith("advanced/"):
            return (1, path)
        if path.startswith("how-to/"):
            return (2, path)
        if path.startswith("deployment/"):
            return (3, path)
        return (4, path)

    filtered = sorted({u for u in locs if _keep(u)}, key=_rank)
    targets: list[FetchTarget] = []
    for url in filtered[:limit]:
        path = url.replace("https://fastapi.tiangolo.com/", "").strip("/")
        stem = _slugify(path.replace("/", "_"))
        targets.append(
            FetchTarget(
                framework="fastapi",
                engine_version=FASTAPI_VERSION,
                doc_id=f"fastapi-{stem}",
                fetch_url=url,
                source_url=url,
                fmt="html",
                rel_name=f"fastapi/{stem}.md",
            )
        )
    return targets


async def _fetch_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    target: FetchTarget,
    out_dir: Path,
    *,
    force: bool,
    max_chars: int,
) -> dict[str, str] | None:
    dest = out_dir / target.rel_name
    if dest.exists() and not force:
        return {
            "doc_id": target.doc_id,
            "framework": target.framework,
            "engine_version": target.engine_version,
            "source_url": target.source_url,
            "local_path": target.rel_name,
            "status": "cached",
        }

    async with sem:
        for attempt in range(3):
            try:
                resp = await client.get(target.fetch_url)
                if resp.status_code == 404:
                    return None
                if resp.status_code in {429, 500, 502, 503, 504}:
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                raw = resp.text
                if target.fmt == "html":
                    body_md = html_to_markdown(_strip_doc_html_noise(raw))
                else:
                    body_md = rst_to_markdown(raw)
                body_md = _cap_on_block_boundary(body_md, max_chars=max_chars)
                if len(body_md) < 80:
                    return None
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(_with_frontmatter(target, body_md), encoding="utf-8")
                return {
                    "doc_id": target.doc_id,
                    "framework": target.framework,
                    "engine_version": target.engine_version,
                    "source_url": target.source_url,
                    "local_path": target.rel_name,
                    "status": "fetched",
                }
            except httpx.HTTPError:
                if attempt == 2:
                    return None
                await asyncio.sleep(1.0 * (attempt + 1))
    return None


async def fetch_all(
    out_dir: Path,
    *,
    godot_limit: int = 160,
    blender_limit: int = 120,
    fastapi_limit: int = 120,
    concurrency: int = 12,
    force: bool = False,
    clean: bool = False,
    max_chars: int = 22_000,
) -> list[dict[str, str]]:
    if clean and out_dir.exists():
        for sub in ("godot", "blender", "fastapi"):
            target_sub = out_dir / sub
            if target_sub.exists():
                shutil.rmtree(target_sub)
    out_dir.mkdir(parents=True, exist_ok=True)

    headers = {"User-Agent": USER_AGENT}
    limits = httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(headers=headers, timeout=25.0, follow_redirects=True, limits=limits) as client:
        godot_t, blender_t, fastapi_t = await asyncio.gather(
            discover_godot_targets(client, godot_limit),
            discover_blender_targets(client, blender_limit),
            discover_fastapi_targets(client, fastapi_limit),
        )
        targets = godot_t + blender_t + fastapi_t
        print(
            f"Discovered {len(targets)} targets "
            f"(godot={len(godot_t)}, blender={len(blender_t)}, fastapi={len(fastapi_t)})"
        )

        sem = asyncio.Semaphore(concurrency)
        results = await asyncio.gather(
            *[
                _fetch_one(client, sem, t, out_dir, force=force, max_chars=max_chars)
                for t in targets
            ]
        )

    records = [r for r in results if r is not None]
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    by_fw: dict[str, int] = {}
    for rec in records:
        by_fw[rec["framework"]] = by_fw.get(rec["framework"], 0) + 1
    print(f"Saved {len(records)} official doc pages to {out_dir}: {by_fw}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch official Godot, Blender, and FastAPI docs.")
    parser.add_argument("--out-dir", default="data/raw", help="Target directory for cached Markdown docs.")
    parser.add_argument("--godot-limit", type=int, default=160)
    parser.add_argument("--blender-limit", type=int, default=120)
    parser.add_argument("--fastapi-limit", type=int, default=120)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--max-chars", type=int, default=22_000)
    parser.add_argument("--force", action="store_true", help="Re-download already cached pages.")
    parser.add_argument("--clean", action="store_true", help="Remove existing framework folders before fetching.")
    args = parser.parse_args()

    asyncio.run(
        fetch_all(
            Path(args.out_dir),
            godot_limit=args.godot_limit,
            blender_limit=args.blender_limit,
            fastapi_limit=args.fastapi_limit,
            concurrency=args.concurrency,
            force=args.force,
            clean=args.clean,
            max_chars=args.max_chars,
        )
    )


if __name__ == "__main__":
    main()
