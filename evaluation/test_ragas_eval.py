import json
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from evaluation import ragas_eval
from src.generation import MultimodalRAGGenerator


class EvaluationTests(unittest.TestCase):
    def test_offline_uses_fixture_without_initializing_generator(self):
        cases = ragas_eval.load_cases(ragas_eval.HERE / "golden_dataset.json")
        with patch("src.generation.MultimodalRAGGenerator") as generator:
            responses = ragas_eval.collect_responses(cases, Namespace(offline=True))
        generator.assert_not_called()
        self.assertEqual(len(responses), 5)
        self.assertEqual(responses[0]["response"], cases[0]["answer"])
        self.assertEqual(responses[0]["retrieved_contexts"], cases[0]["retrieved_contexts"])

    def test_reports_fail_for_low_and_missing_scores(self):
        passing = {"id": "case", **ragas_eval.THRESHOLDS}
        with TemporaryDirectory() as tmp:
            args = Namespace(
                output=Path(tmp), offline=True, dataset="test",
                judge_model="judge", embedding_model="embed",
            )
            self.assertTrue(ragas_eval.write_report([passing], args))
            self.assertFalse(ragas_eval.write_report(
                [passing, {**passing, "id": "other", "faithfulness": None, "context_recall": 0.0}],
                args,
            ))
            report = json.loads((args.output / "report.json").read_text())
            self.assertFalse(report["metrics"]["faithfulness"]["passed"])
            self.assertFalse(report["metrics"]["context_recall"]["passed"])
            self.assertEqual(report["metrics"]["faithfulness"]["scored_cases"], 1)
            self.assertIn("other,,", (args.output / "scores.csv").read_text())

    @patch("src.generation.ChatOpenAI")
    @patch("src.generation.MultimodalQdrantRetriever")
    @patch.dict("os.environ", {"OPENAI_API_KEY": "unused"})
    def test_live_captures_the_text_used_in_generation(self, retriever, llm):
        mocked_retriever = retriever.return_value
        mocked_retriever.collection_name = "sandbox"
        mocked_retriever.retrieve_with_scores.return_value = [
            (Document(page_content="evidence " * 100), 0.9),
            (Document(page_content="not in the prompt"), 0.8),
        ]
        llm.return_value.invoke.return_value = AIMessage(content="Example answer")
        generator = MultimodalRAGGenerator(max_images=0, max_context_chars=160)
        with patch("src.generation.MultimodalRAGGenerator", Mock(return_value=generator)):
            rows = ragas_eval.collect_responses(
                [{"id": "case", "question": "Question?", "reference": "Reference"}],
                Namespace(offline=False, collection="sandbox", top_k=2),
            )
        self.assertEqual(rows[0]["response"], "Example answer")
        self.assertEqual(len(rows[0]["retrieved_contexts"]), 1)
        excerpt = rows[0]["retrieved_contexts"][0]
        self.assertTrue(excerpt.endswith("[Context truncated]"))
        prompt = llm.return_value.invoke.call_args.args[0][1].content[0]["text"]
        self.assertIn(excerpt, prompt)
        mocked_retriever.retrieve_with_scores.assert_called_once()
        self.assertNotIn("retrieved_contexts", generator.answer_question("Question?"))
        mocked_retriever.retrieve_with_scores.return_value = []
        self.assertEqual(
            generator.answer_question("Question?", include_retrieved_contexts=True)["retrieved_contexts"],
            [],
        )


if __name__ == "__main__":
    unittest.main()
