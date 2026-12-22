import unittest

from app import app


class DataEngineeringPageTest(unittest.TestCase):
    def test_page_and_home_link(self):
        client = app.test_client()

        page = client.get("/data-engineering")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Data with purpose.", page.data)
        self.assertIn(b"fictional", page.data.lower())
        self.assertIn(b"Three questions, one reliable-data mindset.", page.data)
        self.assertIn(b'class="language-sql"', page.data)
        self.assertIn(b"l.loan_id IS NULL", page.data)
        self.assertIn(b"ROW_NUMBER() OVER", page.data)
        self.assertIn(b"NOT EXISTS", page.data)
        self.assertIn(b"COALESCE(SUM(d.total_deposits), 0)", page.data)
        self.assertIn(b"Fictional example data", page.data)
        self.assertIn(b"Requests by month", page.data)
        self.assertIn(b"Requests by branch", page.data)
        self.assertIn(b"Batch quality", page.data)
        self.assertIn(b"2,200", page.data)

        home = client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn(b'href="/data-engineering"', home.data)


if __name__ == "__main__":
    unittest.main()
