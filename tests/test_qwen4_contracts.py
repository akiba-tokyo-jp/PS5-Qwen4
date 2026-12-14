# SPDX-License-Identifier: MIT
"""Verify Qwen4-35B-A3B geometry, PS5 Direct-RAM bank limits, and namespace isolation."""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Qwen4ContractTest(unittest.TestCase):
    def setUp(self):
        self.app = json.loads((ROOT / "config/app.json").read_text(encoding="utf-8"))
        self.geom = json.loads((ROOT / "config/qwen4_geometry.json").read_text(encoding="utf-8"))
        self.lock = json.loads(
            (ROOT / "native/qwen4/dependencies.lock.json").read_text(encoding="utf-8")
        )

    def test_no_ci_workflows_exist(self):
        self.assertFalse((ROOT / ".github/workflows").exists())

    def test_title_and_cache_namespaces_do_not_collide_with_flash_next(self):
        self.assertNotEqual(self.app["title_id"], "PPSA99191")
        self.assertEqual(self.app["title_id"], "PPSA99194")
        self.assertNotEqual(self.app["port"], 8086)
        layout = self.geom["ps5_cache_layout_targets"]
        self.assertNotEqual(layout["moe_residency_magic"], "QWMOER01")
        self.assertNotEqual(layout["ssd_prefix_magic"], "QWPXSSD1")
        self.assertEqual(len(layout["moe_residency_magic"].encode("ascii")), 8)
        self.assertEqual(len(layout["ssd_prefix_magic"].encode("ascii")), 8)

    def test_driver_and_lineage_pins_match_established_assets(self):
        drv = self.lock["ps5_vulkan_inference"]
        self.assertEqual(drv["repository"], "akiba-tokyo-jp/PS5-Vulkan-Inference")
        self.assertEqual(drv["revision"], "9c4bcc0e56b4473007485488831e12e3cc5ac7d3")
        self.assertEqual(drv["profile"], "cumulative-compute-gl2-cache-fastwait")
        self.assertIs(drv["persistent_caches_enabled"], False)

        lineage = self.lock["runtime_lineage"]
        self.assertEqual(lineage["repository"], "akiba-tokyo-jp/PS5-Qwen-Flash-Next")
        self.assertEqual(lineage["revision"], "33121b844490304ec308f8e9d62b0cdb009335ec")
        self.assertEqual(self.lock["model"]["revision"], self.geom["target"]["revision"])

    def test_qwen4_35b_a3b_exact_geometry_and_bank_pricing(self):
        t = self.geom["target"]
        layout = self.geom["ps5_cache_layout_targets"]

        self.assertEqual(t["gdn_layers"] + t["qsa_layers"], t["num_hidden_layers"])
        self.assertEqual(t["gdn_layers"], 30)
        self.assertEqual(t["qsa_layers"], 10)
        self.assertEqual(t["hc_count"] * t["hidden_size"], t["hc_dim"])
        self.assertEqual(t["num_hidden_layers"] * t["num_experts"], t["total_routed_experts"])
        self.assertEqual(t["total_routed_experts"], 10240)

        # Gate + Up + Down parameters per expert: 3 * 2048 * 512 = 3,145,728
        params_per_expert = 3 * t["hidden_size"] * t["moe_intermediate_size"]
        self.assertEqual(params_per_expert, t["params_per_routed_expert"])

        # Q2_K (84 B / 256 elems) for Gate+Up + Q2_0 (72 B / 256 elems) for Down
        gate_up_bytes = (2 * t["hidden_size"] * t["moe_intermediate_size"] // 256) * 84
        down_bytes = (t["hidden_size"] * t["moe_intermediate_size"] // 256) * 72
        slot_bytes = gate_up_bytes + down_bytes
        self.assertEqual(slot_bytes, 983040)
        self.assertEqual(slot_bytes, layout["expert_slot_bytes_q2k_gate_up_q2_0_down"])

        # Per-bank capacity must remain strictly below 1.987 GiB (< 2.00 GiB PS5 BO limit)
        slots_per_bank = layout["target_active_expert_slots"] // layout["direct_ram_banks"]
        bank_bytes = slots_per_bank * slot_bytes
        self.assertLessEqual(bank_bytes, layout["max_bank_bytes"])
        self.assertLess(bank_bytes, 2 * 1024 * 1024 * 1024)

        # GDN F32 recurrent state across 30 layers: 30 * 32 * 128 * 128 * 4 = 62,914,560 B (60 MiB)
        gdn_state_bytes = (
            t["gdn_layers"]
            * t["linear_num_value_heads"]
            * t["linear_key_head_dim"]
            * t["linear_value_head_dim"]
            * 4
        )
        self.assertEqual(gdn_state_bytes, 62914560)
        self.assertEqual(gdn_state_bytes, layout["gdn_f32_recurrent_state_bytes_per_seq"])

        # Strict OS Direct/Flexible reserve floors preserved from PS5-Qwen-Flash-Next
        self.assertGreaterEqual(layout["os_direct_reserve_floor_mib"], 1024)
        self.assertGreaterEqual(layout["os_flexible_reserve_floor_mib"], 264)


if __name__ == "__main__":
    unittest.main()
