import shutil
import subprocess
import unittest
from html.parser import HTMLParser
from unittest.mock import patch

from app import app
from website_config import settings


class InlineScripts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.scripts = []
        self.current = None

    def handle_starttag(self, tag, attrs):
        if tag != "script":
            return
        attrs = dict(attrs)
        script_type = attrs.get("type", "").lower()
        if "src" not in attrs and script_type in (
            "",
            "text/javascript",
            "application/javascript",
            "module",
        ):
            self.current = (script_type, [])

    def handle_data(self, data):
        if self.current is not None:
            self.current[1].append(data)

    def handle_endtag(self, tag):
        if tag == "script" and self.current is not None:
            script_type, parts = self.current
            self.scripts.append((script_type, "".join(parts)))
            self.current = None


class PageQualityTest(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_all_templates_compile(self):
        for name in app.jinja_env.list_templates():
            with self.subTest(template=name):
                app.jinja_env.get_template(name)

    def assert_page_and_inline_scripts(self, path, *, follow_redirects=False, status=200):
        response = self.client.get(path, follow_redirects=follow_redirects)
        try:
            self.assertEqual(response.status_code, status, path)
            if response.mimetype != "text/html":
                return

            node = shutil.which("node")
            self.assertIsNotNone(
                node,
                "Node.js is required to check inline JavaScript syntax.",
            )
            parser = InlineScripts()
            parser.feed(response.get_data(as_text=True))
            for index, (script_type, script) in enumerate(parser.scripts, start=1):
                with self.subTest(path=path, inline_script=index):
                    command = [node, "--check"]
                    if script_type == "module":
                        command.append("--input-type=module")
                    result = subprocess.run(
                        command,
                        input=script,
                        text=True,
                        capture_output=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
        finally:
            response.close()

    def test_static_get_routes_render(self):
        for rule in app.url_map.iter_rules():
            if (
                "GET" not in rule.methods
                or rule.arguments
                or rule.endpoint == "static"
                or rule.rule.startswith("/api/")
            ):
                continue
            with self.subTest(path=rule.rule):
                self.assert_page_and_inline_scripts(rule.rule, follow_redirects=True)

    def test_electrician_topics_render(self):
        topics = (
            "ohms-law", "series-parallel", "safety", "nec", "ac-dc",
            "tools", "transformers", "wire-sizing", "motors", "grounding",
        )
        for topic in topics:
            with self.subTest(topic=topic):
                self.assert_page_and_inline_scripts(f"/learn-electrician/{topic}")

    def test_checkout_with_and_without_paypal_sdk(self):
        self.client.post("/website/cart/add/starter")
        for client_id in ("", "test-client-id"):
            with self.subTest(sdk_enabled=bool(client_id)), patch.object(
                settings, "paypal_client_id", client_id
            ):
                self.assert_page_and_inline_scripts("/website/checkout")

    def test_missing_pages_render_the_error_page(self):
        for path in ("/missing-page", "/learn-electrician/missing-topic"):
            with self.subTest(path=path):
                self.assert_page_and_inline_scripts(path, status=404)


if __name__ == "__main__":
    unittest.main()
