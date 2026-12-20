import unittest

from app import app


class IdeTest(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_page_and_nav(self):
        page = self.client.get("/ide")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"monokai", page.data)
        self.assertIn(b'class="ide-workspace"', page.data)
        self.assertIn(b'id="ide-example-select"', page.data)
        self.assertIn(b'id="ide-example-code"', page.data)
        self.assertIn(b'id="ide-editor"', page.data)
        self.assertIn(b'<optgroup label="Data science">', page.data)
        self.assertIn(b'<optgroup label="Machine learning">', page.data)
        self.assertIn(b'<optgroup label="Artificial intelligence">', page.data)
        self.assertIn(b'value="linear-regression"', page.data)
        self.assertIn(b'value="neural-network"', page.data)
        self.assertLess(page.data.index(b'id="ide-example-select"'), page.data.index(b'id="ide-editor"'))
        self.assertIn(b'href="/ide"', self.client.get("/").data)

    def test_run_code(self):
        res = self.client.post("/api/ide/run", json={"code": "print(6*7)"})
        data = res.get_json()
        self.assertEqual(data["stdout"].strip(), "42")
        self.assertEqual(data["exit_code"], 0)

    def test_run_numpy_code(self):
        res = self.client.post("/api/ide/run", json={
            "code": "import numpy as np\nprint(np.mean([2, 4, 6]))"
        })
        data = res.get_json()
        self.assertEqual(data["stdout"].strip(), "4.0")
        self.assertEqual(data["exit_code"], 0)

    def test_shell_command_and_error(self):
        res = self.client.post("/api/ide/run", json={"code": "1/0", "command": "python3 main.py; ls"})
        data = res.get_json()
        self.assertIn("ZeroDivisionError", data["stderr"])
        self.assertIn("main.py", data["stdout"])

    def test_timeout(self):
        import app as mod
        old, mod.IDE_TIMEOUT = mod.IDE_TIMEOUT, 1
        try:
            res = self.client.post("/api/ide/run", json={"code": "while True: pass"})
        finally:
            mod.IDE_TIMEOUT = old
        self.assertTrue(res.get_json()["timed_out"] or res.get_json()["exit_code"] != 0)
