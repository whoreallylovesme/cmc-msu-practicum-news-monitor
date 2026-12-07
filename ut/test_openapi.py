import unittest

from runtime.visualization.openapi import merge_schemas


class OpenApiTests(unittest.TestCase):
    def test_public_routes_resolve_through_outer_gateway(self):
        merged = merge_schemas({
            "web_master": {"paths": {"/api/config": {"get": {}}}},
            "visualization": {"paths": {"/health": {"get": {}}}},
            "ml": {"paths": {"/models": {"get": {}}}},
        })
        self.assertIn("/api/config", merged["paths"])
        self.assertIn("/health", merged["paths"])
        self.assertIn("/services/ml/models", merged["paths"])
        self.assertNotIn("/services/web_master/api/config", merged["paths"])


if __name__ == "__main__":
    unittest.main()
