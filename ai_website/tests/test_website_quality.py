import unittest

from app import app


class WebsiteQualityTest(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_cart_add_remove_and_complete_flow(self):
        add_response = self.client.post("/website/cart/add/starter")
        self.assertEqual(add_response.status_code, 302)

        cart_response = self.client.get("/website/cart")
        self.assertEqual(cart_response.status_code, 200)
        self.assertIn(b"Starter Site", cart_response.data)

        complete_response = self.client.post(
            "/website/checkout/complete",
            json={"orderID": "demo-order"},
        )
        self.assertEqual(complete_response.status_code, 200)
        self.assertEqual(
            complete_response.get_json(),
            {"status": "ok", "order_id": "demo-order"},
        )

        checkout_response = self.client.get("/website/checkout")
        self.assertEqual(checkout_response.status_code, 302)

    def test_corrupt_cart_session_is_ignored(self):
        with self.client.session_transaction() as session:
            session["cart"] = {
                "starter": 2,
                "invalid_quantity": -1,
                "missing_type": "many",
            }

        response = self.client.get("/website/cart")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Starter Site", response.data)
        self.assertNotIn(b"invalid_quantity", response.data)
        self.assertNotIn(b"missing_type", response.data)

    def test_contact_form_rejects_missing_fields(self):
        response = self.client.post(
            "/website/demo/contact",
            json={"fname": "Ryan"},
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(
            response.get_json(),
            {"error": "All fields are required."},
        )

    def test_json_endpoints_reject_non_object_payloads(self):
        for endpoint in ("/website/checkout/complete", "/website/demo/contact"):
            with self.subTest(endpoint=endpoint):
                response = self.client.post(endpoint, json=[])

                self.assertEqual(response.status_code, 400)
                self.assertEqual(
                    response.get_json(),
                    {"error": "JSON body must be an object."},
                )


if __name__ == "__main__":
    unittest.main()
