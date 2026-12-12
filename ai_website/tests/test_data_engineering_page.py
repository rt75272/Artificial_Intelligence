import unittest

from app import app


class DataEngineeringPageTest(unittest.TestCase):
    def test_page_and_home_link(self):
        client = app.test_client()

        page = client.get("/data-engineering")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Data with purpose.", page.data)
        self.assertIn(b"fictional", page.data.lower())

        home = client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn(b'href="/data-engineering"', home.data)


if __name__ == "__main__":
    unittest.main()
