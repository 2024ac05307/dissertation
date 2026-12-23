"""Index Neo4j PolicyClause records and public policy text in Qdrant.

Install dependencies with ``pip install -r requirements.txt``. Set
``NEO4J_PASSWORD`` in ``.env`` or the process environment and, when needed,
``QDRANT_URL``/``QDRANT_API_KEY``.
The default action recreates the collection. ``--collection-action upsert``
refreshes PolicyClause records and successfully fetched public sources while
preserving unrelated points in the collection.
"""

import argparse
import hashlib
import html
import json
import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from dotenv import load_dotenv

MODEL_NAME = "BAAI/bge-large-en-v1.5"
VECTOR_SIZE = 1024
COLLECTION_NAME = "policy_clauses"
BASE_DIR = Path(__file__).resolve().parent
UPSERT_BATCH_SIZE = 96
MIN_PUBLIC_BLOCK_CHARS = 35
MIN_PUBLIC_CHUNK_CHARS = 100
BOILERPLATE_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bchat with us\b",
        r"\bhours of operation\b",
        r"\bcookie preferences?\b",
        r"\bprivacy preference center\b",
        r"\bmanage cookies\b",
        r"\baccept all cookies\b",
        r"\bskip to (?:main )?content\b",
        r"\baccessibility menu\b",
    )
)
NEO4J_QUERY = """
MATCH (pc:PolicyClause)
RETURN pc.clause_id AS clause_id, pc.section AS section,
       pc.rule_text AS rule_text, pc.source_url AS source_url
ORDER BY clause_id
"""
SUPPLEMENTAL_POLICY_URLS = (
    "https://www.verizon.com/support/trade-in-program-faqs/",
    "https://www.verizon.com/support/device-payment-faqs/",
    "https://www.verizon.com/support/return-exchange-procedures/",
    "https://www.verizon.com/support/welcome-unlimited-faqs/",
    "https://www.verizon.com/support/unlimited-plus-faqs/",
    "https://www.verizon.com/support/unlimited-ultimate-2-faqs/",
)
SKIP_TAGS = {"script", "style", "svg", "noscript", "nav", "footer", "header", "form"}


@dataclass(frozen=True)
class Document:
    point_id: str
    text: str
    payload: dict[str, Any]


class PolicyTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self.skip_depth = 0
        self.in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in SKIP_TAGS:
            self.skip_depth += 1
        if tag == "title":
            self.in_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag in SKIP_TAGS and self.skip_depth:
            self.skip_depth -= 1
        if tag == "title":
            self.in_title = False
        if tag in {"p", "li", "h1", "h2", "h3", "h4", "br", "title"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.title_parts.append(data)
        if not self.skip_depth and not self.in_title:
            self.parts.append(data)


def canonical_text(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def split_text(text: str, max_chars: int = 1200) -> list[str]:
    normalized = canonical_text(text)
    if not normalized:
        return []
    chunks: list[str] = []
    current = ""
    for sentence in re.split(r"(?<=[.!?])\s+", normalized):
        while len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(sentence[:max_chars].strip())
            sentence = sentence[max_chars:].strip()
        candidate = f"{current} {sentence}".strip()
        if current and len(candidate) > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def stable_point_id(
    source_type: str,
    source_url: str,
    text: str,
    identity: str = "",
    include_text: bool = True,
) -> str:
    content = f"\0{text}" if include_text else ""
    identity_hash = hashlib.sha256(
        f"{source_type}\0{source_url}\0{identity}{content}".encode()
    ).hexdigest()
    return str(uuid.uuid5(uuid.NAMESPACE_URL, identity_hash))


def build_clause_documents(records: list[dict[str, Any]]) -> list[Document]:
    documents: list[Document] = []
    for record in records:
        clause_id = record.get("clause_id")
        section = record.get("section")
        text = canonical_text(str(record.get("rule_text") or ""))
        source_url = record.get("source_url")
        if not clause_id or not section or not text or not source_url:
            raise ValueError("Each PolicyClause needs clause_id, section, rule_text, and source_url.")
        payload = {
            "source_type": "policy_clause",
            "source_url": source_url,
            "clause_id": clause_id,
            "section": section,
            "text": text,
            "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
        documents.append(
            Document(
                point_id=stable_point_id(
                    "policy_clause", source_url, text, str(clause_id), include_text=False
                ),
                text=text,
                payload=payload,
            )
        )
    return documents


def build_public_page_documents(
    source_url: str,
    page_html: str,
    fetched_at: str | None = None,
) -> list[Document]:
    parser = PolicyTextParser()
    parser.feed(page_html)
    page_title = canonical_text(" ".join(parser.title_parts)) or source_url
    blocks = [
        block
        for raw_block in "".join(parser.parts).splitlines()
        if len(block := canonical_text(raw_block)) >= MIN_PUBLIC_BLOCK_CHARS
        and not any(pattern.search(block) for pattern in BOILERPLATE_PATTERNS)
    ]
    chunks = [
        chunk
        for chunk in split_text(" ".join(blocks))
        if len(chunk) >= MIN_PUBLIC_CHUNK_CHARS
        and not any(pattern.search(chunk) for pattern in BOILERPLATE_PATTERNS)
    ]
    fetched = fetched_at or datetime.now(timezone.utc).isoformat()
    documents: list[Document] = []
    for chunk_index, text in enumerate(chunks):
        payload = {
            "source_type": "public_policy_page",
            "source_url": source_url,
            "source_title": page_title,
            "chunk_index": chunk_index,
            "fetched_at": fetched,
            "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "text": text,
        }
        documents.append(
            Document(
                point_id=stable_point_id(
                    "public_policy_page",
                    source_url,
                    "",
                    str(chunk_index),
                    include_text=False,
                ),
                text=text,
                payload=payload,
            )
        )
    return documents


def fetch_public_page(source_url: str) -> str:
    request = Request(
        source_url,
        headers={"User-Agent": "PolicyResearchIndexer/1.0 (academic policy text indexing)"},
    )
    with urlopen(request, timeout=25) as response:
        content_type = response.headers.get("Content-Type", "")
        if "text/html" not in content_type.lower():
            raise ValueError("source did not return HTML")
        body = response.read(10_000_001)
    if len(body) > 10_000_000:
        raise ValueError("source exceeded the 10 MB limit")
    return body.decode("utf-8", errors="replace")


def fetch_policy_clause_records() -> list[dict[str, Any]]:
    password = os.environ.get("NEO4J_PASSWORD")
    if not password:
        raise RuntimeError("Set NEO4J_PASSWORD to the password for the Neo4j instance.")
    from neo4j import GraphDatabase

    uri = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    username = os.environ.get("NEO4J_USERNAME", "neo4j")
    driver = GraphDatabase.driver(uri, auth=(username, password))
    try:
        with driver.session() as session:
            records = [dict(record) for record in session.run(NEO4J_QUERY)]
    finally:
        driver.close()
    if not records:
        raise RuntimeError("Neo4j returned no PolicyClause records; load the expanded seed first.")
    return records


def load_environment(env_path: Path = BASE_DIR / ".env") -> None:
    load_dotenv(dotenv_path=env_path, override=False)


class QdrantREST:
    def __init__(self, base_url: str, api_key: str | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        headers = {"Accept": "application/json"}
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        if self.api_key:
            headers["api-key"] = self.api_key
        request = Request(self.base_url + path, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=45) as response:
                content = response.read()
        except HTTPError as error:
            if error.code == 404:
                raise
            raise RuntimeError(f"Qdrant HTTP request failed with status {error.code}.") from None
        except (URLError, TimeoutError):
            raise RuntimeError("Could not reach the configured Qdrant endpoint.") from None
        if not content:
            return {}
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            raise RuntimeError("Qdrant returned a non-JSON response.") from None
        if not isinstance(result, dict):
            raise RuntimeError("Qdrant returned an unexpected response shape.")
        return result

    def collection_info(self, collection_name: str) -> dict[str, Any]:
        return self.request("GET", f"/collections/{quote(collection_name, safe='')}")

    def collection_dimension(self, collection_name: str) -> int | None:
        result = self.collection_info(collection_name).get("result", {})
        vectors = result.get("config", {}).get("params", {}).get("vectors")
        if isinstance(vectors, dict) and "size" in vectors:
            return int(vectors["size"])
        if isinstance(vectors, dict) and vectors:
            dimensions = {
                int(config["size"])
                for config in vectors.values()
                if isinstance(config, dict) and "size" in config
            }
            return dimensions.pop() if len(dimensions) == 1 else None
        return None

    def collection_distance(self, collection_name: str) -> str | None:
        result = self.collection_info(collection_name).get("result", {})
        vectors = result.get("config", {}).get("params", {}).get("vectors")
        if isinstance(vectors, dict) and "distance" in vectors:
            return str(vectors["distance"]).lower()
        if isinstance(vectors, dict) and vectors:
            distances = {
                str(config["distance"]).lower()
                for config in vectors.values()
                if isinstance(config, dict) and "distance" in config
            }
            return distances.pop() if len(distances) == 1 else None
        return None

    def collection_exists(self, collection_name: str) -> bool:
        try:
            self.collection_info(collection_name)
            return True
        except HTTPError as error:
            if error.code == 404:
                return False
            raise

    def prepare_collection(self, collection_name: str, action: str) -> None:
        exists = self.collection_exists(collection_name)
        if action == "recreate":
            if exists:
                self.request("DELETE", f"/collections/{quote(collection_name, safe='')}")
            self.request(
                "PUT",
                f"/collections/{quote(collection_name, safe='')}",
                {"vectors": {"size": VECTOR_SIZE, "distance": "Cosine"}},
            )
        elif exists:
            dimension = self.collection_dimension(collection_name)
            if dimension != VECTOR_SIZE:
                raise RuntimeError(
                    f"Existing collection has dimension {dimension}; expected {VECTOR_SIZE}. "
                    "Use --collection-action recreate to replace it."
                )
            if self.collection_distance(collection_name) != "cosine":
                raise RuntimeError(
                    "Existing collection does not use cosine distance. "
                    "Use --collection-action recreate to replace it."
                )
        else:
            self.request(
                "PUT",
                f"/collections/{quote(collection_name, safe='')}",
                {"vectors": {"size": VECTOR_SIZE, "distance": "Cosine"}},
            )

    def upsert(self, collection_name: str, points: list[dict[str, Any]]) -> None:
        for offset in range(0, len(points), UPSERT_BATCH_SIZE):
            self.request(
                "PUT",
                f"/collections/{quote(collection_name, safe='')}/points?wait=true",
                {"points": points[offset : offset + UPSERT_BATCH_SIZE]},
            )

    def delete_by_filter(
        self, collection_name: str, point_filter: dict[str, Any]
    ) -> None:
        self.request(
            "POST",
            f"/collections/{quote(collection_name, safe='')}/points/delete?wait=true",
            {"filter": point_filter},
        )

    def verify_search(
        self, collection_name: str, query_vector: list[float], limit: int = 3
    ) -> list[dict[str, Any]]:
        response = self.request(
            "POST",
            f"/collections/{quote(collection_name, safe='')}/points/query",
            {"query": query_vector, "limit": limit, "with_payload": True},
        )
        result = response.get("result", {})
        points = result.get("points", []) if isinstance(result, dict) else result
        if not isinstance(points, list) or not points:
            raise RuntimeError("Qdrant retrieval verification returned no points.")
        return points


def embed_documents(documents: list[Document]) -> list[list[float]]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)
    dimension = model.get_sentence_embedding_dimension()
    if dimension != VECTOR_SIZE:
        raise RuntimeError(f"{MODEL_NAME} produced dimension {dimension}; expected {VECTOR_SIZE}.")
    embeddings = model.encode(
        [document.text for document in documents],
        batch_size=16,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    if len(embeddings) != len(documents):
        raise RuntimeError("Embedding count did not match the document count.")
    vectors = []
    for embedding in embeddings:
        vector = [float(value) for value in embedding]
        if len(vector) != VECTOR_SIZE:
            raise RuntimeError(f"Embedding dimension {len(vector)} did not match {VECTOR_SIZE}.")
        vectors.append(vector)
    return vectors


def index_documents(
    documents: list[Document],
    qdrant: QdrantREST,
    collection_name: str,
    collection_action: str,
    public_sources_to_replace: set[str] | None = None,
) -> None:
    if not documents:
        raise ValueError("No policy documents are available for indexing.")
    vectors = embed_documents(documents)
    qdrant.prepare_collection(collection_name, collection_action)
    if collection_action == "upsert":
        qdrant.delete_by_filter(
            collection_name,
            {"must": [{"key": "source_type", "match": {"value": "policy_clause"}}]},
        )
        for source_url in sorted(public_sources_to_replace or set()):
            qdrant.delete_by_filter(
                collection_name,
                {
                    "must": [
                        {
                            "key": "source_type",
                            "match": {"value": "public_policy_page"},
                        },
                        {"key": "source_url", "match": {"value": source_url}},
                    ]
                },
            )
    points = [
        {"id": document.point_id, "vector": vector, "payload": document.payload}
        for document, vector in zip(documents, vectors)
    ]
    qdrant.upsert(collection_name, points)
    dimension = qdrant.collection_dimension(collection_name)
    if dimension != VECTOR_SIZE:
        raise RuntimeError(f"Collection dimension is {dimension}; expected {VECTOR_SIZE}.")
    if qdrant.collection_distance(collection_name) != "cosine":
        raise RuntimeError("Collection does not use cosine distance.")
    qdrant.verify_search(collection_name, vectors[0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", default=os.environ.get("QDRANT_COLLECTION", COLLECTION_NAME))
    parser.add_argument(
        "--collection-action",
        choices=("recreate", "upsert"),
        default="recreate",
        help=(
            "recreate replaces the collection; upsert refreshes indexed policy sources "
            "and preserves unrelated points"
        ),
    )
    parser.add_argument(
        "--skip-public-fetch",
        action="store_true",
        help="index PolicyClause records only; by default official policy pages are fetched too",
    )
    return parser.parse_args()


def main() -> None:
    load_environment()
    args = parse_args()
    records = fetch_policy_clause_records()
    documents = build_clause_documents(records)
    public_source_count = 0
    public_chunk_count = 0
    failed_source_count = 0
    public_sources_to_replace: set[str] = set()
    source_urls = {record["source_url"] for record in records if record.get("source_url")}
    if not args.skip_public_fetch:
        source_urls.update(SUPPLEMENTAL_POLICY_URLS)
        for source_url in sorted(source_urls):
            try:
                page_html = fetch_public_page(source_url)
                page_documents = build_public_page_documents(source_url, page_html)
                if page_documents:
                    public_sources_to_replace.add(source_url)
                public_source_count += 1
                public_chunk_count += len(page_documents)
                if not page_documents:
                    print(f"Public source contained no usable policy text: {source_url}")
                documents.extend(page_documents)
            except (HTTPError, URLError, TimeoutError, ValueError, OSError) as error:
                status = f"HTTP {error.code}" if isinstance(error, HTTPError) else type(error).__name__
                failed_source_count += 1
                print(f"Public source fetch failed ({status}): {source_url}")
    elif source_urls:
        print("Public policy page fetching was skipped by request.")

    qdrant = QdrantREST(
        os.environ.get("QDRANT_URL", "http://localhost:6333"),
        os.environ.get("QDRANT_API_KEY"),
    )
    index_documents(
        documents,
        qdrant,
        args.collection,
        args.collection_action,
        public_sources_to_replace,
    )
    print(
        f"Indexed {len(documents)} documents in {args.collection}: "
        f"{len(records)} PolicyClause records, {public_chunk_count} public-text chunks, "
        f"{public_source_count} public pages fetched, {failed_source_count} fetch failures; "
        f"model={MODEL_NAME}, dimensions={VECTOR_SIZE}, distance=Cosine, "
        f"action={args.collection_action}. Retrieval verification passed."
    )
    if not public_chunk_count and not args.skip_public_fetch:
        print("WARNING: no public page text was indexed; only PolicyClause records are available.")


if __name__ == "__main__":
    main()
