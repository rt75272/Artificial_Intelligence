"""Tests for QuestLog authentication and database-backed state routes."""

import unittest
from unittest.mock import MagicMock, patch

from werkzeug.security import generate_password_hash

from app import app


class HabitGameTest(unittest.TestCase):
    """Verify QuestLog account and persistence API behavior."""

    def setUp(self) -> None:
        """Create a client with database-free test requests.

        Returns:
            None: The test client is ready for use.
        """
        self.client = app.test_client()

    @staticmethod
    def database_mock(row=None) -> tuple[MagicMock, MagicMock]:
        """Build a mocked database context yielding the supplied row.

        Args:
            row: Optional row returned by ``cursor.fetchone``.

        Returns:
            tuple[MagicMock, MagicMock]: Connection and cursor context mocks.
        """
        connection = MagicMock()
        entered_connection = connection.__enter__.return_value
        cursor_context = entered_connection.cursor.return_value
        cursor = cursor_context.__enter__.return_value
        cursor.fetchone.return_value = row
        return connection, cursor

    def test_state_routes_require_authentication(self) -> None:
        """Require an account session before state reads or writes.

        Returns:
            None: Assertions validate both protected endpoints.
        """
        for method, path in (
            ("get", "/api/habit/state"),
            ("put", "/api/habit/state"),
        ):
            with self.subTest(method=method):
                response = getattr(self.client, method)(path, json={"state": {}})
                self.assertEqual(response.status_code, 401)
                self.assertEqual(response.get_json(), {"error": "Not authenticated."})

    def test_registration_creates_a_session_and_normalizes_username(self) -> None:
        """Store the normalized username and session ID after registration.

        Returns:
            None: Assertions validate the registration response and session.
        """
        connection, cursor = self.database_mock((12,))
        with patch("habit_game._database_connection", return_value=connection):
            response = self.client.post(
                "/api/habit/register",
                json={"username": "  Adventurer  ", "password": "secret1"},
            )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(
            response.get_json(),
            {"ok": True, "username": "adventurer"},
        )
        self.assertNotEqual(cursor.execute.call_args.args[1][1], "secret1")
        with self.client.session_transaction() as active_session:
            self.assertEqual(active_session["habit_user_id"], 12)
            self.assertEqual(active_session["habit_username"], "adventurer")

    def test_login_rejects_an_incorrect_password(self) -> None:
        """Reject accounts when the submitted password hash does not match.

        Returns:
            None: Assertions validate the unauthorized response.
        """
        connection, _ = self.database_mock(
            (8, generate_password_hash("correct-password"))
        )
        with patch("habit_game._database_connection", return_value=connection):
            response = self.client.post(
                "/api/habit/login",
                json={"username": "hero", "password": "wrong-password"},
            )

        self.assertEqual(response.status_code, 401)
        self.assertEqual(
            response.get_json(),
            {"error": "Invalid username or password."},
        )

    def test_authenticated_state_is_read_from_postgresql(self) -> None:
        """Return the saved JSONB object and username for the active account.

        Returns:
            None: Assertions validate the loaded state response.
        """
        saved_state = {"hero": {"name": "Pixel Knight", "level": 4}}
        connection, _ = self.database_mock(("hero", saved_state))
        with self.client.session_transaction() as active_session:
            active_session["habit_user_id"] = 4

        with patch("habit_game._database_connection", return_value=connection):
            response = self.client.get("/api/habit/state")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json(),
            {"state": saved_state, "username": "hero"},
        )

    def test_authenticated_state_is_upserted_as_an_object(self) -> None:
        """Accept object state and execute the PostgreSQL upsert.

        Returns:
            None: Assertions validate the save response and SQL execution.
        """
        connection, cursor = self.database_mock()
        with self.client.session_transaction() as active_session:
            active_session["habit_user_id"] = 9

        with patch("habit_game._database_connection", return_value=connection):
            response = self.client.put(
                "/api/habit/state",
                json={"state": {"hero": {"level": 2}}},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"ok": True})
        self.assertIn("ON CONFLICT", cursor.execute.call_args.args[0])

    def test_state_payload_must_be_an_object(self) -> None:
        """Reject malformed JSON state before querying PostgreSQL.

        Returns:
            None: Assertions validate the client error.
        """
        with self.client.session_transaction() as active_session:
            active_session["habit_user_id"] = 9

        response = self.client.put(
            "/api/habit/state",
            json={"state": ["not", "an", "object"]},
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.get_json(),
            {"error": "State must be a JSON object."},
        )

    def test_questlog_page_exposes_live_telemetry_without_browser_storage(self) -> None:
        """Render the redesigned console and its database-backed chart controls.

        Returns:
            None: Assertions validate the telemetry and persistence UI contract.
        """
        response = self.client.get("/demos/questlog")
        page = response.get_data(as_text=True)

        self.assertEqual(response.status_code, 200)
        self.assertIn("PulseForge", page)
        self.assertIn('id="signal-ring"', page)
        self.assertIn('id="activity-chart"', page)
        self.assertIn("recordActivity('habit-win')", page)
        self.assertNotIn("localStorage", page)


if __name__ == "__main__":
    unittest.main()
