import shutil
from pathlib import Path
import tempfile
import unittest
from scripts.install_verified_macos_app import bundle_files
from scripts.studio_release_cleanup import prepare_cleanup, validate_before_install, cleanup_after_install, verify_archive


class StudioCleanupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / "review/Studio.app"
        self.target = self.root / "Dist/Studio.app"
        self.obsolete = self.root / "Dist/Studio-old.app"
        for directory in (self.source, self.target, self.obsolete):
            directory.mkdir(parents=True)
            (directory / "source.py").write_text("old" if directory != self.source else "new")
            (directory / "backend").write_bytes(b"\xcf\xfa\xed\xfe" + b"compiled")
        self.archive = self.root / "old_sources.zip"
        self.plan_file = self.root / "plan.json"

    def prepare(self):
        return prepare_cleanup(self.source, self.target, [self.obsolete], self.archive, self.plan_file)

    def install(self):
        backup = self.root / "outside_dist/old.app"
        backup.parent.mkdir()
        self.target.rename(backup)
        shutil.copytree(self.source, self.target)
        return {"status": "installed", "target": str(self.target), "backup": str(backup)}

    def test_archives_unique_source_once_then_deletes_only_exact_old_entries(self):
        plan = self.prepare()
        validate_before_install(plan)
        self.assertEqual(len({item["sha256"] for item in plan["source_archive_manifest"]["files"]}), 1)
        self.assertFalse(any(item["path"].endswith("backend") for item in plan["source_archive_manifest"]["files"]))
        extra = self.root / "Dist/unrelated"; extra.mkdir()
        installed = self.install()
        result = cleanup_after_install(plan, installed, bundle_files(self.source))
        self.assertEqual(result["status"], "cleaned")
        self.assertTrue(self.target.is_dir())
        self.assertTrue(extra.is_dir())
        self.assertFalse(self.obsolete.exists())
        self.assertFalse(Path(installed["backup"]).exists())
        verify_archive(plan)

    def test_changed_archive_or_old_entry_prevents_any_removal(self):
        plan = self.prepare()
        installed = self.install()
        (self.obsolete / "new.py").write_text("new edit")
        with self.assertRaisesRegex(ValueError, "changed"):
            cleanup_after_install(plan, installed, bundle_files(self.source))
        self.assertTrue(self.obsolete.is_dir())
        self.assertTrue(Path(installed["backup"]).is_dir())
        self.archive.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "archive changed"):
            verify_archive(plan)

    def test_changed_normal_app_and_target_in_allowlist_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "exact obsolete"):
            prepare_cleanup(self.source, self.target, [self.target], self.archive, self.plan_file)
        plan = self.prepare()
        (self.target / "source.py").write_text("changed")
        with self.assertRaisesRegex(ValueError, "installed app changed"):
            validate_before_install(plan)


if __name__ == "__main__":
    unittest.main()
