import unittest

from app import app


class LearnIdeExamplesTest(unittest.TestCase):
    def test_ide_has_editor_and_selectable_reference_examples(self):
        client = app.test_client()

        page = client.get("/learn")

        self.assertEqual(page.status_code, 200)
        self.assertIn(b'class="ide-workspace"', page.data)
        self.assertIn(b'id="ideCode" class="ide-editor"', page.data)
        self.assertIn(b'id="codeExampleSelect"', page.data)
        self.assertIn(b'id="codeExampleCode"', page.data)
        self.assertIn(b'id="loadExampleBtn"', page.data)
        self.assertIn(b"renderCodeExamples(idx)", page.data)
        self.assertIn(b"grid-template-columns: minmax(0, 1.25fr)", page.data)


if __name__ == "__main__":
    unittest.main()
