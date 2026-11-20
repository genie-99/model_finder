"""External tool contracts and an offline round trip through a real Chroma index."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import chromadb
from langchain_core.tools import ToolException

from model_finder.config import Settings, get_settings
from model_finder.tools import evidence
from model_finder.tools.models import get_model_details, search_models
from model_finder.tools.papers import _parse


def _vectors(texts):
    return [
        [1.0 + text.lower().count("audio"), 1.0 + text.lower().count("vision")]
        for text in texts
    ]


class SettingsTest(unittest.TestCase):
    def test_full_sdk_endpoints_and_relative_storage(self):
        with patch.dict(os.environ, {
            "LLM_BASE_URL": "https://gateway.example/v1/chat/completions/",
            "EMBEDDING_BASE_URL": "https://gateway.example/v1/embeddings",
            "EMBEDDING_MODE": "api",
            "CHROMA_PATH": "./corpus",
        }):
            get_settings.cache_clear()
            self.addCleanup(get_settings.cache_clear)
            settings = get_settings()
        self.assertEqual(settings.llm_base_url, "https://gateway.example/v1")
        self.assertEqual(settings.embedding_base_url, "https://gateway.example/v1")
        self.assertEqual(settings.chroma_path, Path(evidence.__file__).resolve().parents[1] / "corpus")

    def test_embedding_error_names_the_missing_setting(self):
        settings = Settings(embedding_mode="api", embedding_model="example", embedding_base_url="https://example.com/v1")
        with self.assertRaisesRegex(ToolException, "EMBEDDING_API_KEY") as raised:
            evidence._embedding_function(settings)
        self.assertNotIn("EMBEDDING_BASE_URL", str(raised.exception))


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.settings = Settings(chroma_path=Path(directory), chunk_size=80, chunk_overlap=12)
        self.enterContext(patch.object(evidence, "get_settings", return_value=self.settings))
        self.embed = MagicMock(side_effect=_vectors)
        self.enterContext(patch.object(evidence, "_embedding_function", return_value=self.embed))
        self.contents = {
            "https://example.com/audio": "The manual discusses audio. " * 8,
            "https://example.com/vision": "The manual discusses vision. " * 8,
        }
        self.enterContext(patch.object(evidence, "_download", side_effect=self.download))

    def download(self, url, settings):
        return self.contents[url].encode(), "text/plain", url

    def ingest(self, model_id, subject):
        return evidence.ingest_source.invoke({
            "model_id": model_id, "source_url": f"https://example.com/{subject}", "title": subject,
        })

    def search(self, model_id, term):
        return evidence.retrieve_evidence.invoke({
            "model_id": model_id, "criterion_id": "task", "query": term, "limit": 1,
        })

    def test_empty_model_index_does_not_embed_or_create_files(self):
        result = self.search("org/model", "audio")
        self.assertEqual(result["status"], "NO_INDEX")
        self.assertIsNone(result["evidence"])
        self.assertEqual(result["matches"], [])
        self.embed.assert_not_called()
        self.assertEqual(list(self.settings.chroma_path.iterdir()), [])

    def test_scoped_vector_search_and_citation_readback(self):
        audio = self.ingest("org/model", "audio")
        vision = self.ingest("org/model", "vision")
        foreign = self.ingest("org/another", "vision")
        result = self.search("org/model", "vision vision")
        self.assertEqual(result["status"], "OK")
        hit = result["matches"][0]
        self.assertIn(hit["chunk_id"], vision["chunk_ids"])
        self.assertEqual(hit["model_id"], "org/model")
        self.assertEqual(hit["source_url"], "https://example.com/vision")
        self.assertEqual(result["evidence"]["chunk_ids"], [hit["chunk_id"]])
        self.assertTrue((self.settings.chroma_path / "chroma.sqlite3").is_file())
        order = [hit["chunk_id"], audio["chunk_ids"][0], hit["chunk_id"]]
        chunks = evidence.read_evidence_chunks.invoke({"model_id": "org/model", "chunk_ids": order})
        self.assertEqual([chunk["chunk_id"] for chunk in chunks], order)
        self.assertEqual(chunks[0]["text"], hit["text"])
        with self.assertRaises(ToolException):
            evidence.read_evidence_chunks.invoke({"model_id": "org/model", "chunk_ids": foreign["chunk_ids"]})

    def test_reingest_uses_stored_vectors_and_supersedes_old_text(self):
        old = self.ingest("org/model", "audio")
        self.embed.reset_mock()
        self.assertEqual(self.ingest("org/model", "audio")["chunk_ids"], old["chunk_ids"])
        self.embed.assert_not_called()
        self.contents["https://example.com/audio"] = "Revised text explains vision."
        revised = self.ingest("org/model", "audio")
        hit = self.search("org/model", "audio")["matches"][0]
        self.assertIn(hit["chunk_id"], revised["chunk_ids"])
        self.assertNotIn(hit["chunk_id"], old["chunk_ids"])
        previous = evidence.read_evidence_chunks.invoke({"model_id": "org/model", "chunk_ids": old["chunk_ids"][:1]})
        self.assertFalse(previous[0]["active"])

    def test_legacy_chunks_without_active_metadata_are_searchable(self):
        with evidence._collection(self.settings) as collection:
            collection.add(ids=["older"], documents=["audio"], embeddings=_vectors(["audio"]),
                           metadatas=[{"model_id": "org/model", "title": "Archived", "source_url": "https://example.com/audio"}])
        self.assertEqual(self.search("org/model", "audio")["evidence"]["chunk_ids"], ["older"])

    def test_partially_embedded_replacement_preserves_active_source_then_retries(self):
        old_ids = self.ingest("org/model", "audio")["chunk_ids"]
        self.contents["https://example.com/audio"] = "vision " * 720
        batches = []

        def fail_second(texts):
            batches.append(len(texts))
            if len(batches) == 2:
                raise ToolException("임베딩 API가 일시적으로 응답하지 않습니다.")
            return _vectors(texts)

        self.embed.side_effect = fail_second
        with self.assertRaises(ToolException):
            self.ingest("org/model", "audio")
        self.assertEqual(batches[0], 64)
        self.embed.side_effect = _vectors
        self.assertIn(self.search("org/model", "vision")["matches"][0]["chunk_id"], old_ids)
        self.embed.reset_mock()
        new_ids = self.ingest("org/model", "audio")["chunk_ids"]
        self.assertEqual(len(self.embed.call_args.args[0]), len(new_ids) - 64)
        self.assertIn(self.search("org/model", "vision")["matches"][0]["chunk_id"], new_ids)

    def test_reopens_existing_project_collection_by_original_full_endpoint(self):
        settings = self.settings.model_copy(update={
            "embedding_mode": "api", "embedding_base_url": "https://example.com/v1", "embedding_model": "old-model",
        })
        former = {**evidence._embedding_identity(settings), "endpoint": "https://example.com/v1/embeddings"}
        with chromadb.PersistentClient(path=str(settings.chroma_path)) as client:
            collection = client.create_collection(
                evidence._collection_name(settings, former), embedding_function=None,
                metadata={"embedding_fingerprint": evidence._digest(former)},
            )
            collection.add(ids=["existing"], embeddings=_vectors(["audio"]), documents=["audio"],
                           metadatas=[{"model_id": "org/model", "source_url": "https://example.com/audio"}])
        with patch.object(evidence, "get_settings", return_value=settings):
            self.assertEqual(self.search("org/model", "audio")["evidence"]["chunk_ids"], ["existing"])

    def test_reopens_collection_with_explicit_operator_name(self):
        with chromadb.PersistentClient(path=str(self.settings.chroma_path)) as client:
            collection = client.create_collection(self.settings.chroma_collection, embedding_function=None)
            collection.add(ids=["custom"], embeddings=_vectors(["audio"]), documents=["audio"],
                           metadatas=[{"model_id": "org/model", "source": "https://example.com/audio"}])
        hit = self.search("org/model", "audio")["matches"][0]
        self.assertEqual((hit["chunk_id"], hit["source_url"]), ("custom", "https://example.com/audio"))

    def test_vector_without_document_provenance_cannot_be_cited(self):
        with evidence._collection(self.settings) as collection:
            collection.add(ids=["unverified"], embeddings=_vectors(["audio"]), documents=["audio"],
                           metadatas=[{"model_id": "org/model"}])
        with self.assertRaisesRegex(ToolException, "출처 URL"):
            self.search("org/model", "audio")
        with self.assertRaisesRegex(ToolException, "출처 URL"):
            evidence.read_evidence_chunks.invoke({"model_id": "org/model", "chunk_ids": ["unverified"]})


class ExternalToolTest(unittest.TestCase):
    def test_language_filter_and_download_order_are_sent_to_hub(self):
        with patch("model_finder.tools.models._get_json", return_value=[]) as fetch:
            self.assertEqual(search_models.invoke({"task_type": "summarization", "language": "ko"}), [])
        path, params = fetch.call_args.args
        self.assertEqual(path, "/api/models")
        self.assertEqual((params["pipeline_tag"], params["filter"], params["sort"], params["direction"]),
                         ("summarization", "ko", "downloads", -1))

    def test_model_card_and_metadata_refer_to_the_resolved_commit(self):
        sha = "1" * 40
        data = {"id": "org/model", "sha": sha, "pipeline_tag": "summarization",
                "safetensors": {"total": 123}, "cardData": {"license": "mit"}}
        with patch("model_finder.tools.models._get_json", return_value=data), \
             patch("model_finder.tools.models.get_settings", return_value=Settings()):
            details = get_model_details.invoke({"model_id": "org/model"})
        self.assertEqual(details["candidate"]["revision"], sha)
        self.assertIn(f"/resolve/{sha}/", details["model_card_url"])
        self.assertEqual(details["parameter_count"], 123)

    def test_arxiv_feed_refers_to_versioned_paper(self):
        xml = b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2401.01234v2</id><title>Demo</title><summary>Paper abstract.</summary><author><name>A. Author</name></author></entry></feed>'
        paper, = _parse(xml, 1)
        self.assertEqual(paper["authors"], ["A. Author"])
        self.assertEqual(paper["pdf_url"], "https://arxiv.org/pdf/2401.01234v2")
