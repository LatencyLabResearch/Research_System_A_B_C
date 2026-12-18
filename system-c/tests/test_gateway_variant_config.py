import re
import unittest
from pathlib import Path


SYSTEM_C = Path(__file__).resolve().parents[1]


class GatewayVariantConfigurationTests(unittest.TestCase):
    def test_compose_passes_variant_to_nginx_with_cu_default(self):
        compose = (SYSTEM_C / "docker-compose.yml").read_text(encoding="utf-8")
        nginx = compose.split("  nginx:", 1)[1].split("  # ---------------- base pool", 1)[0]
        self.assertRegex(nginx, r"(?m)^\s+C_MODEL_VARIANT:\s*\$\{C_MODEL_VARIANT:-CU\}\s*$")

    def test_openresty_preserves_variant_in_worker_environment(self):
        config = (SYSTEM_C / "nginx" / "nginx.conf").read_text(encoding="utf-8")
        lua = (SYSTEM_C / "nginx" / "lua" / "config.lua").read_text(encoding="utf-8")
        self.assertRegex(config, r"(?m)^env C_MODEL_VARIANT;\s*$")
        self.assertIn("variant~='CU' and variant~='CW'", lua)


if __name__ == "__main__":
    unittest.main()
