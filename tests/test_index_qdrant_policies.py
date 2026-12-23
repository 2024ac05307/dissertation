import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from index_qdrant_policies import (
    Document,
    QdrantREST,
    build_clause_documents,
    build_public_page_documents,
    index_documents,
    load_environment,
    main,
)


class PolicyDocumentTests(unittest.TestCase):
    def test_clause_document_contains_text_and_provenance(self):
        documents = build_clause_documents(
            [
                {
                    "clause_id": "RULE_1",
                    "section": "Trade-in",
                    "rule_text": "Credits stop after early payoff.",
                    "source_url": "https://example.test/terms",
                }
            ]
        )
        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0].payload["source_type"], "policy_clause")
        self.assertEqual(documents[0].payload["source_url"], "https://example.test/terms")
        self.assertEqual(documents[0].payload["clause_id"], "RULE_1")
        self.assertTrue(documents[0].payload["content_sha256"])

    def test_clause_point_id_is_stable_when_rule_text_changes(self):
        first = build_clause_documents(
            [
                {
                    "clause_id": "RULE_1",
                    "section": "Trade-in",
                    "rule_text": "Credits stop after early payoff.",
                    "source_url": "https://example.test/terms",
                }
            ]
        )
        updated = build_clause_documents(
            [
                {
                    "clause_id": "RULE_1",
                    "section": "Trade-in",
                    "rule_text": "Credits stop after payoff before the agreement ends.",
                    "source_url": "https://example.test/terms",
                }
            ]
        )
        self.assertEqual(first[0].point_id, updated[0].point_id)
        self.assertNotEqual(first[0].payload["content_sha256"], updated[0].payload["content_sha256"])

    def test_page_chunks_filter_boilerplate_and_short_text(self):
        policy_a = (
            "The trade-in credit is applied over eligible monthly bill cycles and requires "
            "the customer to keep an eligible service plan active."
        )
        policy_b = (
            "Customers can review return eligibility and applicable restocking charges in the "
            "official policy terms before completing a device purchase."
        )
        page_documents = build_public_page_documents(
            "https://example.test/policy",
            "<html><title>Terms</title><main>"
            f"<p>{policy_a}</p><p>Chat with us for hours of operation.</p><p>{policy_b}</p>"
            "<script>private or irrelevant script text</script><p>OK</p></main></html>",
            fetched_at="2026-01-01T00:00:00+00:00",
        )
        self.assertEqual(len(page_documents), 1)
        self.assertIn(policy_a, page_documents[0].text)
        self.assertIn(policy_b, page_documents[0].text)
        self.assertNotIn("Chat with us", page_documents[0].text)
        self.assertNotIn("private or irrelevant", page_documents[0].text)
        self.assertEqual(page_documents[0].payload["source_title"], "Terms")
        self.assertEqual(
            page_documents[0].payload["fetched_at"], "2026-01-01T00:00:00+00:00"
        )
        short_documents = build_public_page_documents(
            "https://example.test/short",
            "<main><p>Short UI text.</p><p>OK</p></main>",
        )
        self.assertEqual(short_documents, [])

    def test_long_html_title_does_not_bleed_into_policy_chunk(self):
        title = "Important Trade In Program Terms and Conditions"
        policy_text = (
            "The trade-in credit is applied over eligible monthly bill cycles and requires "
            "the customer to keep an eligible service plan active."
        )

        documents = build_public_page_documents(
            "https://example.test/policy",
            f"<html><head><title>{title}</title></head><body><p>{policy_text}</p></body></html>",
        )

        self.assertEqual(len(documents), 1)
        self.assertNotIn(title, documents[0].text)
        self.assertIn(policy_text, documents[0].text)

    def test_page_point_ids_are_repeatable(self):
        long_text = (
            "The public policy describes eligibility requirements and explains how customers "
            "may review the terms before beginning a device return or trade-in process."
        )
        first = build_public_page_documents(
            "https://example.test/policy", f"<main><p>{long_text}</p></main>", "first"
        )
        second = build_public_page_documents(
            "https://example.test/policy", f"<main><p>{long_text}</p></main>", "second"
        )
        self.assertEqual(first[0].point_id, second[0].point_id)

    def test_public_point_id_updates_when_policy_text_changes(self):
        first_text = (
            "The trade-in credit is applied over eligible monthly bill cycles and requires "
            "the customer to keep an eligible service plan active."
        )
        updated_text = (
            "The trade-in amount is applied over eligible monthly bill cycles and requires "
            "the customer to keep an eligible service plan active."
        )
        first = build_public_page_documents(
            "https://example.test/policy", f"<main><p>{first_text}</p></main>", "first"
        )
        updated = build_public_page_documents(
            "https://example.test/policy", f"<main><p>{updated_text}</p></main>", "second"
        )

        self.assertEqual(first[0].point_id, updated[0].point_id)
        self.assertNotEqual(
            first[0].payload["content_sha256"], updated[0].payload["content_sha256"]
        )


class QdrantConfigTests(unittest.TestCase):
    def test_collection_configuration_reports_dimension_and_cosine(self):
        class FakeQdrant(QdrantREST):
            def __init__(self):
                pass

            def collection_info(self, collection_name):
                return {
                    "result": {
                        "config": {
                            "params": {"vectors": {"size": 1024, "distance": "Cosine"}}
                        }
                    }
                }

        qdrant = FakeQdrant()
        self.assertEqual(qdrant.collection_dimension("policies"), 1024)
        self.assertEqual(qdrant.collection_distance("policies"), "cosine")

    def test_upsert_sends_multiple_batches(self):
        class FakeQdrant(QdrantREST):
            def __init__(self):
                self.batch_sizes = []

            def request(self, method, path, body=None):
                self.batch_sizes.append(len(body["points"]))
                return {}

        qdrant = FakeQdrant()
        qdrant.upsert("policies", [{"id": index} for index in range(205)])
        self.assertEqual(qdrant.batch_sizes, [96, 96, 13])

    def test_index_upsert_refreshes_policy_sources_and_verifies_retrieval(self):
        class FakeQdrant:
            def __init__(self):
                self.deletion_filters = []
                self.upserted_points = []
                self.prepared_action = None
                self.verified_vector = None

            def prepare_collection(self, collection_name, action):
                self.prepared_action = action

            def delete_by_filter(self, collection_name, point_filter):
                self.deletion_filters.append(point_filter)

            def upsert(self, collection_name, points):
                self.upserted_points.extend(points)

            def collection_dimension(self, collection_name):
                return 1024

            def collection_distance(self, collection_name):
                return "cosine"

            def verify_search(self, collection_name, query_vector):
                self.verified_vector = query_vector
                return [{"id": "point-1"}]

        document = Document(
            point_id="point-1",
            text="A policy clause.",
            payload={"source_type": "policy_clause", "source_url": "https://example.test/p"},
        )
        vector = [0.25] * 1024
        qdrant = FakeQdrant()

        with patch("index_qdrant_policies.embed_documents", return_value=[vector]):
            index_documents(
                [document],
                qdrant,
                "policies",
                "upsert",
                {"https://example.test/p"},
            )

        self.assertEqual(qdrant.prepared_action, "upsert")
        self.assertEqual(len(qdrant.deletion_filters), 2)
        self.assertEqual(qdrant.upserted_points[0]["id"], "point-1")
        self.assertEqual(qdrant.verified_vector, vector)

    def test_empty_public_page_is_not_marked_for_upsert_replacement(self):
        record = {
            "clause_id": "RULE_1",
            "section": "Trade-in",
            "rule_text": "Credits stop after early payoff.",
            "source_url": "https://example.test/policy",
        }
        output = io.StringIO()
        with (
            patch("index_qdrant_policies.load_environment"),
            patch("index_qdrant_policies.parse_args") as parse_args,
            patch(
                "index_qdrant_policies.fetch_policy_clause_records",
                return_value=[record],
            ),
            patch("index_qdrant_policies.SUPPLEMENTAL_POLICY_URLS", ()),
            patch(
                "index_qdrant_policies.fetch_public_page",
                return_value="<html><title>JavaScript required</title><body></body></html>",
            ),
            patch("index_qdrant_policies.index_documents") as index_mock,
            redirect_stdout(output),
        ):
            parse_args.return_value = SimpleNamespace(
                skip_public_fetch=False,
                collection="policies",
                collection_action="upsert",
            )
            main()

        self.assertEqual(index_mock.call_args.args[4], set())
        self.assertIn("no usable policy text", output.getvalue())

    def test_dotenv_loads_neo4j_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            env_path = Path(directory) / ".env"
            env_path.write_text("NEO4J_PASSWORD=fake-test-password\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                load_environment(env_path)
                self.assertEqual(os.environ["NEO4J_PASSWORD"], "fake-test-password")


if __name__ == "__main__":
    unittest.main()
