import unittest

from app import app


class RemovedHousingDemoTest(unittest.TestCase):
    def test_housing_demo_is_not_available(self):
        client = app.test_client()
        projects = client.get("/projects")

        self.assertEqual(projects.status_code, 200)
        self.assertNotIn(b"Housing Price Prediction", projects.data)
        self.assertIn(b"Linear Regression", projects.data)
        self.assertEqual(client.get("/demos/housing-prices").status_code, 404)
        self.assertEqual(client.post("/api/house-price", json={}).status_code, 404)


if __name__ == "__main__":
    unittest.main()
