import tempfile
import unittest
from pathlib import Path

from khmer_learning.train_demo import CORPUS, EOS, UNKNOWN, NGramModel, load_corpus, tokenize


class TrainingDemoTests(unittest.TestCase):
    def test_context_order_changes_the_observed_khmer_prediction(self):
        train = load_corpus(CORPUS)["train"]
        prompt = tokenize("ហាង ត្រូវ")
        bigram = NGramModel.fit(train, order=2, alpha=0.1)
        trigram = NGramModel.fit(train, order=3, alpha=0.1)
        self.assertEqual(bigram.predict(prompt)[1][0][0], "ពិនិត្យ")
        context, distribution = trigram.predict(prompt)
        self.assertEqual(context, prompt)
        token, probability, count = distribution[0]
        self.assertEqual((token, count), ("រាប់", 3))
        self.assertAlmostEqual(probability, 3.1 / 11.0)
        self.assertAlmostEqual(sum(item[1] for item in distribution), 1.0)

    def test_fallback_and_held_out_words_keep_vocabulary_fixed(self):
        model = NGramModel.fit([("a", "b"), ("a", "b")], order=3, alpha=0.1)
        context, output = model.predict(("unknown_text", "a"))
        self.assertEqual(context, ("a",))
        self.assertEqual(output[0][0], "b")
        self.assertEqual(set(model.vocabulary), {"a", "b", EOS, UNKNOWN})
        loss, targets = model.evaluate([("never_in_training",)])
        self.assertGreater(loss, 0)
        self.assertEqual(targets, 2)

    def test_rejects_duplicate_normalized_text_in_separate_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            path.write_text(
                '{"id":"one","split":"train","text":"a b"}\n'
                '{"id":"two","split":"validation","text":"a  b"}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate normalized text"):
                load_corpus(path)


if __name__ == "__main__":
    unittest.main()
