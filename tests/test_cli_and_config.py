"""CLI, fail-closed config, zero-lookahead enforcement, --embed, and demo end-to-end tests."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from io_formats import LoaderError  # noqa: E402
from trade_autopsy import ConfigError, load_and_validate_config, main, run_autopsy  # noqa: E402


class TestCliAndConfig(unittest.TestCase):
    def test_unknown_config_key_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "bad.toml"
            cfg.write_text('[project]\nname = "x"\nunknown_key = 1\n[inputs.trades]\nfile = "t.csv"\n', encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_and_validate_config(cfg)

    def test_feature_lookahead_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "trades.csv").write_text(
                "trade_id,entry_ts,exit_ts,side,entry_price,return\n"
                "T1,2025-01-01T02:00:00Z,2025-01-01T04:00:00Z,long,100,-0.01\n",
                encoding="utf-8",
            )
            # feature_ts is 03:00 > entry_ts 02:00 -> MUST fail closed!
            (p / "features.csv").write_text(
                "trade_id,feature_ts,f1\n"
                "T1,2025-01-01T03:00:00Z,1.23\n",
                encoding="utf-8",
            )
            cfg_p = p / "cfg.toml"
            cfg_p.write_text(
                '[project]\nname = "lk"\n'
                '[inputs.trades]\nfile = "trades.csv"\n'
                '[inputs.features]\nfile = "features.csv"\nfeature_ts_col = "feature_ts"\n',
                encoding="utf-8",
            )
            cfg = load_and_validate_config(cfg_p)
            with self.assertRaises(LoaderError):
                run_autopsy(cfg, p)

    def test_minimal_trades_only_marks_optional_modules_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            rows = ["trade_id,entry_ts,exit_ts,side,entry_price,return,exit_reason"]
            for i in range(10):
                r = -0.01 if i % 2 == 0 else 0.02
                rows.append(f"T{i},2025-01-01T{i:02d}:00:00Z,2025-01-01T{i:02d}:30:00Z,long,100,{r},stop_loss")
            (p / "trades.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
            cfg_p = p / "min.toml"
            cfg_p.write_text('[project]\nname = "min"\n[inputs.trades]\nfile = "trades.csv"\nexit_reason_col = "exit_reason"\n', encoding="utf-8")
            report = run_autopsy(load_and_validate_config(cfg_p), p)
            mods = report["modules"]
            self.assertEqual(mods["module1_mae_mfe_taxonomy"]["status"], "unavailable")
            self.assertEqual(mods["module2_edge_ratio"]["status"], "unavailable")
            self.assertEqual(mods["module3_wick_sweep_audit"]["status"], "unavailable")
            self.assertEqual(mods["module6_meta_labeling"]["status"], "unavailable")
            self.assertIn(mods["module4_loss_clustering"]["status"], ("clear", "caution", "warning"))

    def test_demo_end_to_end_json_markdown_and_embed(self) -> None:
        demo_cfg = REPO_ROOT / "examples/trade-autopsy.toml"
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            out_json = p / "autopsy.json"
            out_md_zh = p / "autopsy_zh.md"
            out_md_en = p / "autopsy_en.md"
            html = p / "page.html"
            html.write_text('<html><body><script type="application/json" id="trade-autopsy-data">{}</script></body></html>', encoding="utf-8")

            rc_zh = main(["--config", str(demo_cfg), "--json", str(out_json), "--markdown", str(out_md_zh), "--embed", str(html)])
            self.assertEqual(rc_zh, 0)
            rc_en = main(["--config", str(demo_cfg), "--markdown", str(out_md_en), "--lang", "en"])
            self.assertEqual(rc_en, 0)

            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["tool"], "trade-autopsy")
            self.assertEqual(data["project"]["total_trades"], 240)
            for mkey, mod in data["modules"].items():
                self.assertNotEqual(mod["status"], "unavailable", f"{mkey} unexpectedly unavailable")
            # Planted signals recovered on demo dataset
            self.assertIn("dist_ma20_atr", data["modules"]["module6_meta_labeling"]["replicated_features"])
            self.assertGreater(data["modules"]["module3_wick_sweep_audit"]["wick_reclaim_rate"], 0.30)
            self.assertIn("trade-autopsy", out_md_zh.read_text(encoding="utf-8"))
            self.assertIn("trade-autopsy Forensic Report", out_md_en.read_text(encoding="utf-8"))
            self.assertIn('"demo-synthetic-strategy"', html.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
