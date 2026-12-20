import unittest

import app as app_module
from app import app


class ApiQualityTest(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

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
