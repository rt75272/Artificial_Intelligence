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


class WebDevelopmentPageTest(unittest.TestCase):
    def test_page_renders_with_examples_and_nav(self):
        client = app.test_client()
        page = client.get("/web-development")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Flask", page.data)
        self.assertIn(b'class="language-python"', page.data)
        self.assertIn(b"{{ task.title }}", page.data)
        self.assertIn(b'href="/web-development"', client.get("/").data)


if __name__ == "__main__":
    unittest.main()
