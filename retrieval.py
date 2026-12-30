"""Document ingestion and LangChain vector retrieval."""
from collections import Counter
import hashlib
from io import BytesIO
import math
import os
from pathlib import Path
import re

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

DOCS_DIR = Path(__file__).parent / "docs"


class LocalHashEmbeddings(Embeddings):
    """Deterministic lexical vectors for offline demos; no model download required."""
    dimensions = 1024

    def embed_query(self, text: str) -> list[float]:
        words = re.findall(r"\b\w+\b", text.lower())
        features = Counter(words + [f"{a}_{b}" for a, b in zip(words, words[1:])])
        vector = [0.0] * self.dimensions
        for word, count in features.items():
            digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
            vector[int.from_bytes(digest, "little") % self.dimensions] += 1 + math.log(count)
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


def make_embeddings():
    mode = os.getenv("EMBEDDING_MODE", "auto").lower()
    if mode not in {"auto", "local", "openai"}:
        raise ValueError("EMBEDDING_MODE must be auto, local, or openai")
    if mode == "openai" or (mode == "auto" and os.getenv("OPENAI_API_KEY")):
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))
    return LocalHashEmbeddings()


def parse_document(name: str, content: bytes) -> Document:
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(BytesIO(content))
        text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
    elif suffix in {".txt", ".md"}:
        text = content.decode("utf-8-sig")
    else:
        raise ValueError("Only PDF, TXT and Markdown documents are supported")
    return Document(page_content=text, metadata={"source": Path(name).name})


def build_store(uploads: list[tuple[str, bytes]] | None = None) -> InMemoryVectorStore:
    documents = [parse_document(p.name, p.read_bytes()) for p in sorted(DOCS_DIR.glob("*"))
                 if p.suffix.lower() in {".txt", ".md", ".pdf"}]
    for name, content in uploads or []:
        doc = parse_document(name, content)
        doc.metadata["source"] = "upload-" + doc.metadata["source"]
        documents.append(doc)
    chunks = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120).split_documents(documents)
    for i, chunk in enumerate(chunks):
        chunk.metadata["citation"] = f"{chunk.metadata['source']}#{i + 1}"
    store = InMemoryVectorStore(embedding=make_embeddings())
    if chunks:
        store.add_documents(chunks)
    return store


def retrieve(store: InMemoryVectorStore, question: str, k: int = 4) -> list[dict]:
    matches = store.similarity_search_with_score(question, k=k)
    # Zero-score results have no lexical overlap with the query.
    return [{"citation": doc.metadata["citation"], "text": doc.page_content, "score": float(score)}
            for doc, score in matches if score > 0.000001]
