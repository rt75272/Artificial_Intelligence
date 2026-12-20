import html
import json
import re
import unittest
from urllib.parse import quote

from jinja2 import DictLoader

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

    def example(self, section, language):
        page = app.test_client().get("/web-development").get_data(as_text=True)
        article = re.search(
            rf'<article\b[^>]*id="{section}"[^>]*>(.*?)</article>', page, re.S
        ).group(1)
        code = re.search(
            rf'<code class="language-{language}">(.*?)</code>', article, re.S
        ).group(1)
        return html.unescape(code)

    def example_app(self, section):
        namespace = {"__name__": __name__}
        exec(self.example(section, "python"), namespace)
        return namespace["app"]

    def test_greeting_escapes_user_input(self):
        client = self.example_app("hello-flask").test_client()
        name = "<img src=x onerror=alert(1)>"
        response = client.get("/users/" + quote(name, safe=""))
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"&lt;img", response.data)
        self.assertNotIn(b"<img", response.data)

    def test_form_example_shows_form_and_validation_messages(self):
        example_app = self.example_app("forms")
        example_app.jinja_loader = DictLoader({
            "new_task.html": self.example("forms", "django"),
            "tasks.html": self.example("templates", "django"),
            "base.html": "{% block content %}{% endblock %}",
        })
        client = example_app.test_client()
        self.assertIn(b'name="title"', client.get("/tasks/new").data)
        self.assertIn(b"A title is required.", client.post("/tasks/new", data={"title": " "}).data)
        self.assertIn(
            b"Keep titles under 100 characters.",
            client.post("/tasks/new", data={"title": "x" * 101}).data,
        )
        response = client.post("/tasks/new", data={"title": "Test task"}, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Test task", response.data)

    def test_api_rejects_non_object_json(self):
        client = self.example_app("json-api").test_client()
        for value in (["x"], "x", 42, True, None, [], {}, 0):
            with self.subTest(value=value):
                response = client.post(
                    "/api/books", data=json.dumps(value), content_type="application/json"
                )
                self.assertEqual(response.status_code, 400)
        self.assertEqual(client.post("/api/books", json={"title": "T", "author": "A"}).status_code, 201)


if __name__ == "__main__":
    unittest.main()
