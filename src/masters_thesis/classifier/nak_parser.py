import html
import io
import re
import tarfile
import zipfile
from pathlib import Path
from typing import Any, IO
import xml.etree.ElementTree as ET

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from bs4 import BeautifulSoup


def decode_xml_bytes(xml_bytes: bytes) -> str:
    """Decode raw XML bytes into a Unicode string using UTF-8 with Latin-1 fallback.

    Attempts strict UTF-8 decoding first. If a `UnicodeDecodeError` occurs due to
    legacy single-byte encodings, falls back to Latin-1 (`ISO-8859-1`), which maps
    every byte `0x00`–`0xFF` to a Unicode code point without raising errors.

    Args:
        xml_bytes: Raw binary XML data read from a file or archive stream.

    Returns:
        The decoded XML content as a Python `str`.
    """
    try:
        return xml_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return xml_bytes.decode("latin-1", errors="replace")


def clean_xml_string(xml_str: str) -> str:
    """Sanitize a decoded XML string for strict XML 1.0 parsing.

    Strips forbidden ASCII control characters (`0x00`–`0x1F` except `\\t`, `\\n`, `\\r`),
    removes `<?xml ...?>` declarations and `<!DOCTYPE ...>` blocks, converts HTML
    named entities (e.g., `&nbsp;`, `&ndash;`) into Unicode characters while
    preserving the five predefined XML entities (`&amp;`, `&lt;`, `&gt;`, `&quot;`,
    `&apos;`), and escapes stray unescaped ampersands (`&`).

    Args:
        xml_str: Decoded XML text that may contain HTML entities, DTDs, or
            illegal control characters.

    Returns:
        A trimmed, well-formed XML string ready for `xml.etree.ElementTree`.
    """
    xml_str = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", xml_str)
    xml_str = re.sub(r"<\?xml[^?]*\?>", "", xml_str)
    xml_str = re.sub(r"<!DOCTYPE[^>\[]*(?:\[[^\]]*\])?\s*>", "", xml_str)

    def _replace_entity(match: re.Match[str]) -> str:
        entity = match.group(0)
        if entity in ("&amp;", "&lt;", "&gt;", "&quot;", "&apos;"):
            return entity
        unescaped = html.unescape(entity)
        if unescaped != entity:
            return "&amp;" if unescaped == "&" else unescaped
        return "&amp;" + entity[1:]

    xml_str = re.sub(r"&[a-zA-Z0-9#]+;", _replace_entity, xml_str)
    xml_str = re.sub(
        r"&(?!amp;|lt;|gt;|quot;|apos;|#\d+;|#x[0-9a-fA-F]+;)", "&amp;", xml_str
    )
    return xml_str.strip()


def _finalize_entry(
    entry: dict[str, Any],
    title: str,
    ingress: str,
    paragraphs: list[str],
    captions: list[str],
    body_author: str,
    body_date: str,
) -> dict[str, Any]:
    """Normalize metadata, decode double-escaped entities, and assemble article fields.

    Corrects the known `'nbo'` language code typo to `'nob'`, infers `'archive_lang'`
    (`'nno'` or `'nob'`) from the `.tar.gz` filename suffix, runs a second
    `html.unescape` pass to resolve double-encoded entities (e.g., `&amp;ndash;`),
    joins non-empty sections (`title`, `ingress`, `body_text`) into `'text'`, and
    flags `'%%'` watermark occurrences.

    Args:
        entry: Document metadata dictionary mutated in place.
        title: Main headline extracted from `<div type="title" level="1">`.
        ingress: Lead paragraph extracted from `<div type="ingress">`.
        paragraphs: Ordered list of body paragraphs and subheadings.
        captions: Ordered list of image/media captions from `<div type="caption">`.
        body_author: Inline byline extracted from `<div type="author">`.
        body_date: Inline dateline extracted from `<div type="date">`.

    Returns:
        The updated `entry` dictionary containing normalized language codes,
        cleaned text fields (`title`, `ingress`, `body_text`, `caption`,
        `body_author`, `body_date`, `text`), and `has_watermark`.
    """
    if entry.get("language") == "nbo":
        entry["language"] = "nob"

    tar_gz_file = entry.get("tar_gz_file", "")
    lang_match = re.search(r"-(nno|nob)\.tar\.gz$", tar_gz_file)
    entry["archive_lang"] = lang_match.group(1) if lang_match else entry.get("language")

    title = html.unescape(title)
    ingress = html.unescape(ingress)
    body_text = html.unescape("\n\n".join(paragraphs))
    caption_text = html.unescape("\n\n".join(captions))

    full_parts = [p for p in [title, ingress, body_text] if p]
    full_text = "\n\n".join(full_parts)

    entry["title"] = title
    entry["ingress"] = ingress
    entry["body_text"] = body_text
    entry["caption"] = caption_text
    entry["body_author"] = html.unescape(body_author)
    entry["body_date"] = html.unescape(body_date)
    entry["has_watermark"] = "%%" in full_text
    entry["text"] = full_text
    return entry


def _extract_div_paragraphs_et(div: ET.Element) -> list[str]:
    """Extract normalized paragraph strings from an ElementTree `<div>` element.

    Preserves paragraph boundaries by extracting text per nested `<p>` element when
    present; otherwise collapses whitespace across all descendant text nodes into a
    single string.

    Args:
        div: An `xml.etree.ElementTree.Element` representing a `<div>` block.

    Returns:
        A list of non-empty, whitespace-normalized paragraph strings.
    """
    p_elems = div.findall(".//p")
    if p_elems:
        blocks = [" ".join("".join(p.itertext()).split()) for p in p_elems]
        return [b for b in blocks if b]
    text = " ".join("".join(div.itertext()).split())
    return [text] if text else []


def _parse_with_bs4_fallback(
    xml_str: str,
    archive_year: str,
    tar_gz_name: str,
) -> dict[str, Any] | None:
    """Parse malformed NAK XML documents using BeautifulSoup's lenient HTML parser.

    Invoked when `ET.fromstring()` fails. Extracts `<header>/<attribute>` key-value
    pairs and structured `<body>/<div>` blocks (`title`, `ingress`, `author`, `date`,
    `caption`, `text`) while preserving `<p>` paragraph breaks.

    Args:
        xml_str: Cleaned XML string that failed strict ElementTree parsing.
        archive_year: Four-digit year string identifying the source archive.
        tar_gz_name: Filename of the source `.tar.gz` bundle.

    Returns:
        A finalized article dictionary if a `<document>` element is found;
        otherwise `None`.
    """
    soup = BeautifulSoup(xml_str, "html.parser")
    doc = soup.find("document")
    if doc is None:
        return None

    entry: dict[str, Any] = {
        "archive_year": archive_year,
        "tar_gz_file": tar_gz_name,
    }

    header = doc.find("header")
    if header:
        for attr in header.find_all("attribute"):
            name = attr.get("name")
            value = attr.get("value")
            if name:
                entry[name] = value

    body = doc.find("body")
    title, ingress, body_author, body_date = "", "", "", ""
    paragraphs: list[str] = []
    captions: list[str] = []

    if body:
        for div in body.find_all("div", recursive=False):
            div_type = div.get("type")
            div_level = str(div.get("level") or "")

            if div_type == "title" and div_level == "1":
                title = " ".join(div.get_text().split())
            elif div_type == "ingress":
                ingress = " ".join(div.get_text().split())
            elif div_type == "author":
                body_author = " ".join(div.get_text().split())
            elif div_type == "date":
                body_date = " ".join(div.get_text().split())
            elif div_type == "caption":
                cap = " ".join(div.get_text().split())
                if cap:
                    captions.append(cap)
            elif div_type in ("title", "text"):
                p_tags = div.find_all("p")
                if p_tags:
                    for p in p_tags:
                        c = " ".join(p.get_text().split())
                        if c:
                            paragraphs.append(c)
                else:
                    c = " ".join(div.get_text().split())
                    if c:
                        paragraphs.append(c)

    return _finalize_entry(entry, title, ingress, paragraphs, captions, body_author, body_date)


def parse_xml_bytes(
    xml_bytes: bytes, archive_year: str = "", tar_gz_name: str = ""
) -> dict[str, Any] | None:
    """Parse raw NAK XML bytes into a structured article dictionary.

    Decodes and sanitizes `xml_bytes`, parses the XML via `xml.etree.ElementTree`
    (falling back to `_parse_with_bs4_fallback` on `ET.ParseError`), extracts all
    `<header>/<attribute>` pairs and `<body>/<div>` text sections, and normalizes
    the output via `_finalize_entry`.

    Args:
        xml_bytes: Raw binary XML content of a single NAK document.
        archive_year: Four-digit year string identifying the source archive.
        tar_gz_name: Filename of the source `.tar.gz` bundle (used to infer
            `archive_lang`).

    Returns:
        A finalized article dictionary containing header metadata and extracted
        text fields, or `None` if no `<document>` element exists.
    """
    xml_str = clean_xml_string(decode_xml_bytes(xml_bytes))

    try:
        root = ET.fromstring(xml_str)
    except ET.ParseError:
        return _parse_with_bs4_fallback(xml_str, archive_year, tar_gz_name)

    if root.tag != "document":
        doc = root.find(".//document")
        if doc is None:
            return None
        root = doc

    entry: dict[str, Any] = {
        "archive_year": archive_year,
        "tar_gz_file": tar_gz_name,
    }

    header = root.find("header")
    if header is not None:
        for attr in header.findall("attribute"):
            name = attr.get("name")
            value = attr.get("value")
            if name:
                entry[name] = value

    body = root.find("body")
    title, ingress, body_author, body_date = "", "", "", ""
    paragraphs: list[str] = []
    captions: list[str] = []

    if body is not None:
        for div in body.findall("div"):
            div_type = div.get("type")
            div_level = div.get("level")

            if div_type == "title" and div_level == "1":
                title = " ".join("".join(div.itertext()).split())
            elif div_type == "ingress":
                ingress = " ".join("".join(div.itertext()).split())
            elif div_type == "author":
                body_author = " ".join("".join(div.itertext()).split())
            elif div_type == "date":
                body_date = " ".join("".join(div.itertext()).split())
            elif div_type == "caption":
                captions.extend(_extract_div_paragraphs_et(div))
            elif div_type in ("title", "text"):
                paragraphs.extend(_extract_div_paragraphs_et(div))

    return _finalize_entry(entry, title, ingress, paragraphs, captions, body_author, body_date)


def parse_tar_gz_stream(
    source: str | Path | IO[bytes], archive_year: str = "", tar_gz_name: str = ""
) -> list[dict[str, Any]]:
    """Extract and parse all `.xml` articles inside a `.tar.gz` file or binary stream.

    Iterates sequentially over members in the gzipped tar archive, skips
    non-regular files and macOS AppleDouble (`._*`) entries, and parses each
    `.xml` document via `parse_xml_bytes`.

    Args:
        source: Filesystem path (`str` or `Path`) to a `.tar.gz` archive, or an
            open binary file-like object (`IO[bytes]`).
        archive_year: Four-digit year label attached to each extracted record.
        tar_gz_name: Archive filename attached to each record and used to infer
            `archive_lang`. Automatically derived from `source` when `source` is
            a `str` or `Path` and this argument is omitted.

    Returns:
        A list of finalized article dictionaries for all valid XML documents in
        the archive.
    """
    records: list[dict[str, Any]] = []
    open_kwargs: dict[str, Any] = (
        {"name": source} if isinstance(source, (str, Path)) else {"fileobj": source}
    )
    if isinstance(source, (str, Path)) and not tar_gz_name:
        tar_gz_name = Path(source).name

    with tarfile.open(mode="r:gz", **open_kwargs) as tar:
        for member in tar:
            basename = Path(member.name).name
            if (
                member.isfile()
                and not basename.startswith("._")
                and basename.lower().endswith(".xml")
            ):
                extracted = tar.extractfile(member)
                if extracted is not None:
                    article = parse_xml_bytes(
                        extracted.read(), archive_year=archive_year, tar_gz_name=tar_gz_name
                    )
                    if article is not None:
                        records.append(article)
    return records


def build_nak_parquet(
    zip_path: str | Path,
    output_parquet: str | Path,
    batch_size: int = 50_000,
) -> int:
    """Stream nested NAK `.zip` -> `.tar` -> `.tar.gz` -> `.xml` archives into a Snappy Parquet file.

    If `output_parquet` is a directory (no `.parquet` suffix), writes to
    `<output_parquet>/<zip_path.stem>.parquet`. Overwrites existing output.

    Args:
        zip_path: Path to the outer `.zip` archive containing yearly `.tar` files.
        output_parquet: Destination `.parquet` file path or output directory.
        batch_size: Rows buffered in memory before flushing a row group. Defaults to 50,000.

    Returns:
        Total number of articles written to the Parquet file.
    """
    zip_path = Path(zip_path)
    output_path = Path(output_parquet)
    if output_path.suffix.lower() != ".parquet":
        output_path = output_path / f"{zip_path.stem}.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    master_cols = [
        "archive_year",
        "tar_gz_file",
        "file",
        "url",
        "source",
        "date",
        "author",
        "gender",
        "class1",
        "class2",
        "language",
        "archive_lang",
        "title",
        "ingress",
        "body_text",
        "caption",
        "body_author",
        "body_date",
        "has_watermark",
        "text",
    ]

    buffer: list[dict[str, Any]] = []
    writer: pq.ParquetWriter | None = None
    total_written = 0

    def _flush(rows: list[dict[str, Any]]) -> None:
        nonlocal writer, total_written
        if not rows:
            return

        df_batch = pd.DataFrame(rows)
        for col in master_cols:
            if col not in df_batch.columns:
                df_batch[col] = None
        df_batch = df_batch[master_cols]

        for col in master_cols:
            if col != "has_watermark":
                df_batch[col] = df_batch[col].astype("string")

        table = pa.Table.from_pandas(df_batch, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(output_path, table.schema, compression="snappy")
        writer.write_table(table)
        total_written += len(rows)

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            tar_names = sorted(
                n for n in zf.namelist()
                if not n.startswith("__MACOSX/")
                and not Path(n).name.startswith("._")
                and n.lower().endswith(".tar")
            )

            for tar_name in tar_names:
                year_match = re.search(r"(\d{4})", tar_name)
                archive_year = year_match.group(1) if year_match else tar_name

                with zf.open(tar_name) as tar_stream:
                    with tarfile.open(fileobj=tar_stream, mode="r|") as outer_tar:
                        for member in outer_tar:
                            basename = Path(member.name).name
                            if (
                                not member.isfile()
                                or member.name.startswith("__MACOSX/")
                                or basename.startswith("._")
                                or not basename.lower().endswith(".tar.gz")
                            ):
                                continue

                            extracted = outer_tar.extractfile(member)
                            if extracted is not None:
                                records = parse_tar_gz_stream(
                                    io.BytesIO(extracted.read()),
                                    archive_year=archive_year,
                                    tar_gz_name=basename,
                                )
                                buffer.extend(records)
                                if len(buffer) >= batch_size:
                                    _flush(buffer)
                                    buffer.clear()

        _flush(buffer)
        buffer.clear()
    finally:
        if writer is not None:
            writer.close()

    return total_written