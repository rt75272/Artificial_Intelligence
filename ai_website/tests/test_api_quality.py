import unittest

import app as app_module
from app import app


class ApiQualityTest(unittest.TestCase):
    json_endpoints = (
        "/api/ide/run",
        "/api/svm",
        "/api/neural-network",
        "/api/game-of-life",
        "/api/pathfinding",
        "/api/monte-carlo-pi",
        "/api/chatbot",
        "/api/password-strength",
        "/api/decision-tree",
        "/api/predict",
        "/predict",
        "/api/fab-yield",
    )

    def setUp(self):
        self.client = app.test_client()

    def test_json_endpoints_reject_non_object_payloads(self):
        for endpoint in self.json_endpoints:
            with self.subTest(endpoint=endpoint):
                response = self.client.post(endpoint, json=[])

                self.assertEqual(response.status_code, 400)
                self.assertEqual(
                    response.get_json(),
                    {"error": "JSON body must be an object."},
                )

    def test_game_of_life_blinker_advances(self):
        grid = [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]

        response = self.client.post("/api/game-of-life", json={"grid": grid})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json()["grid"],
            [
                [0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0],
            ],
        )

    def test_pathfinding_returns_shortest_walkable_path(self):
        response = self.client.post(
            "/api/pathfinding",
            json={
                "grid": [
                    [0, 0, 0],
                    [1, 1, 0],
                    [0, 0, 0],
                ],
                "start": [0, 0],
                "goal": [2, 0],
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json()["path"],
            [[0, 0], [0, 1], [0, 2], [1, 2], [2, 2], [2, 1], [2, 0]],
        )

    def test_pathfinding_rejects_ragged_grids(self):
        response = self.client.post(
            "/api/pathfinding",
            json={"grid": [[0, 0], [0]], "start": [0, 0], "goal": [1, 0]},
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.get_json(),
            {"error": "Grid rows must have equal lengths."},
        )

    def test_game_of_life_rejects_invalid_cell_values(self):
        response = self.client.post(
            "/api/game-of-life",
            json={"grid": [[0, 2], [0, 1]]},
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.get_json(),
            {"error": "Grid cells must be 0 or 1."},
        )

    def test_numeric_parameters_reject_invalid_types(self):
        cases = (
            ("/api/monte-carlo-pi", {"samples": "many"}),
            ("/api/password-strength", {"action": "generate", "length": "long"}),
        )
        for endpoint, payload in cases:
            with self.subTest(endpoint=endpoint):
                response = self.client.post(endpoint, json=payload)
                self.assertEqual(response.status_code, 400)

    def test_chatbot_rejects_non_text_messages(self):
        response = self.client.post("/api/chatbot", json={"message": 42})

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json(), {"error": "Message must be text."})

    def test_ide_rejects_invalid_request_types(self):
        response = self.client.post(
            "/api/ide/run",
            json={"code": 42, "command": "python3 main.py"},
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json(), {"error": "Invalid request."})

    def test_ide_honors_disabled_setting(self):
        previous = app_module.IDE_ENABLED
        app_module.IDE_ENABLED = False
        try:
            response = self.client.post("/api/ide/run", json={"code": "print('hi')"})
        finally:
            app_module.IDE_ENABLED = previous

        self.assertEqual(response.status_code, 403)
        self.assertEqual(
            response.get_json(),
            {"error": "The IDE is disabled on this server."},
        )


if __name__ == "__main__":
    unittest.main()
