import unittest

from app import app


class SoftwareAndMlPagesTest(unittest.TestCase):
    def test_pages_and_nav_links(self):
        client = app.test_client()

        dev = client.get("/software-development")
        self.assertEqual(dev.status_code, 200)
        self.assertIn(b'class="language-python"', dev.data)
        self.assertIn(b"monokai", dev.data)
        self.assertIn(b"def retry", dev.data)

        ml = client.get("/ai-ml")
        self.assertEqual(ml.status_code, 200)
        self.assertIn(b'class="language-python"', ml.data)
        self.assertIn(b"monokai", ml.data)
        self.assertIn(b"make_pipeline", ml.data)

        home = client.get("/")
        self.assertIn(b'href="/software-development"', home.data)
        self.assertIn(b'href="/ai-ml"', home.data)


if __name__ == "__main__":
    unittest.main()
