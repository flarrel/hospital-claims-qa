from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Literal

import numpy as np
import onnxruntime as ort
from qdrant_client import QdrantClient, models
from tokenizers import Tokenizer


@dataclass(frozen=True)
class Passage:
    id: str
    kind: Literal["policy", "drug"]
    version: str
    title: str
    section: str
    url: str
    summary: str
    terms: list[str]

    def citation(self):
        return {
            "id": self.id,
            "label": self.title,
            "detail": f"{self.section} · {self.version}",
            "url": self.url,
        }


def load_passages():
    source = Path(__file__).with_name("sources.json").read_bytes()
    return source, [Passage(**item) for item in json.loads(source)]


class E5:
    def __init__(self, path: Path):
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts: list[str]):
        encoded = self.tokenizer.encode_batch(texts)
        mask = np.array([tokens.attention_mask for tokens in encoded], dtype=np.int64)
        feed = {
            "input_ids": np.array([tokens.ids for tokens in encoded], dtype=np.int64),
            "attention_mask": mask,
        }
        if any(item.name == "token_type_ids" for item in self.session.get_inputs()):
            feed["token_type_ids"] = np.zeros_like(mask)
        hidden = self.session.run(["last_hidden_state"], feed)[0]
        pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        return (pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).tolist()


def terms(text: str):
    return set(re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.casefold()))


class Evidence:
    def __init__(self, runtime: Path):
        self.embedder = E5(runtime / "models" / "e5")
        raw, passages = load_passages()
        self.passages = {passage.id: passage for passage in passages}
        # A new source file builds a new collection before serving any queries.
        self.collection = f"e5_v1_{sha256(raw).hexdigest()[:16]}"
        self.index = QdrantClient(path=str(runtime / "vectors"), force_disable_check_same_thread=True)
        try:
            if self.index.collection_exists(self.collection):
                count = self.index.count(self.collection, exact=True).count
                if count == len(passages):
                    return
                self.index.delete_collection(self.collection)
            vectors = self.embedder.encode([
                f"passage: {p.title}. {p.summary} {' '.join(p.terms)}" for p in passages
            ])
            self.index.create_collection(
                self.collection,
                vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE),
            )
            self.index.upsert(
                self.collection,
                [
                    models.PointStruct(
                        id=index, vector=vector,
                        payload={"id": p.id, "kind": p.kind, "version": p.version},
                    )
                    for index, (p, vector) in enumerate(zip(passages, vectors, strict=True))
                ],
                wait=True,
            )
        except BaseException:
            self.index.close()
            raise

    def search(self, question: str, kind: str, version: str | None = None, *, rerank=True, focus=None):
        filters = [models.FieldCondition(key="kind", match=models.MatchValue(value=kind))]
        if version:
            filters.append(models.FieldCondition(key="version", match=models.MatchValue(value=version)))
        if focus:
            filters.append(models.FieldCondition(key="id", match=models.MatchValue(value=focus)))
        query = self.embedder.encode([f"query: {question}"])[0]
        result = self.index.query_points(
            collection_name=self.collection,
            query=query,
            query_filter=models.Filter(must=filters),
            with_payload=True,
            limit=12,
        ).points
        hits = [(self.passages[hit.payload["id"]], hit.score) for hit in result]
        query_terms = terms(question)

        def rank(hit):
            passage, score = hit
            exact_phrases = sum(
                len(terms(phrase)) for phrase in passage.terms
                if terms(phrase) and terms(phrase) <= query_terms
            )
            return score + min(exact_phrases, 5) * 0.025

        if rerank:
            hits.sort(key=rank, reverse=True)
        return [passage for passage, score in hits[:4] if score >= 0.62]

    def close(self):
        self.index.close()
