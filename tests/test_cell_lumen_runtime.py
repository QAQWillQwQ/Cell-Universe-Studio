from __future__ import annotations

import tempfile
import unittest
import hashlib
import json
from pathlib import Path

from celluniverse_napari_app.runtime.paths import executable_name
from celluniverse_napari_app.algorithms.native_runtime import (
    DEFAULT_CONFIG_NAME,
    DEFAULT_INITIAL_PRIOR_NAME,
    ENV_APP_CONTENTS,
    ENV_BINARY,
    FALLBACK_CONFIG_NAME,
    discover_cell_lumen_runtime,
    runtime_for_config,
)


class CellLumenRuntimeTests(unittest.TestCase):
    def _release_fixture(self, root: Path):
        config = root / "config" / "stage.yaml"
        config.parent.mkdir()
        config.write_text("cell_lumen: {}\n")
        backend = root / "build" / executable_name("celluniverse")
        backend.parent.mkdir()
        backend.write_bytes(b"current backend fixture")
        backend.chmod(0o755)
        release = dict(yaml=config.name, yaml_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                       binary_relative_path="../build/" + backend.name,
                       binary_sha256=hashlib.sha256(backend.read_bytes()).hexdigest())
        index = config.parent / "cell_lumen_neural_stage_release.json"
        index.write_text(json.dumps(release))
        runtime = discover_cell_lumen_runtime({ENV_BINARY: str(root / "old-bundle-backend")})
        return config, backend, index, release, runtime

    def test_registered_yaml_uses_its_verified_backend_instead_of_old_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config, backend, _, _, runtime = self._release_fixture(Path(directory))
            resolved = runtime_for_config(runtime, config)
            self.assertEqual(resolved.binary, backend.resolve())
            self.assertEqual(resolved.source, "verified YAML release backend")
            self.assertEqual(resolved.default_config, runtime.default_config)

    def test_registered_yaml_rejects_changed_binary_and_changed_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config, backend, _, _, runtime = self._release_fixture(Path(directory))
            backend.write_bytes(b"old incompatible backend")
            with self.assertRaisesRegex(ValueError, "backend does not match"):
                runtime_for_config(runtime, config)
            config.write_text("changed YAML\n")
            with self.assertRaisesRegex(ValueError, "YAML changed"):
                runtime_for_config(runtime, config)

    def test_registered_yaml_does_not_fall_back_when_backend_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config, backend, _, _, runtime = self._release_fixture(Path(directory))
            backend.unlink()
            with self.assertRaises(FileNotFoundError):
                runtime_for_config(runtime, config)

    def test_unregistered_configs_keep_existing_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config, _, _, _, runtime = self._release_fixture(Path(directory))
            ordinary = config.with_name("ordinary.yaml")
            ordinary.write_text("cell_lumen: {}\n")
            self.assertIs(runtime_for_config(runtime, ordinary), runtime)

    def test_legacy_release_without_binary_binding_keeps_existing_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config, _, index, release, runtime = self._release_fixture(Path(directory))
            release.pop("binary_relative_path"); release.pop("binary_sha256")
            index.write_text(json.dumps(release))
            self.assertIs(runtime_for_config(runtime, config), runtime)

    def test_development_runtime_is_relative_to_the_studio_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            module_path = workspace / "Cell_Genesis_Studio" / "src" / "celluniverse_napari_app" / "native_runtime.py"
            runtime = discover_cell_lumen_runtime({}, module_path=module_path, argv0=workspace / "python")

            self.assertEqual(
                runtime.binary,
                (workspace / "C++" / "build" / executable_name("celluniverse")).resolve(),
            )
            self.assertEqual(runtime.default_config.name, DEFAULT_CONFIG_NAME)
            self.assertEqual(runtime.fallback_config.name, FALLBACK_CONFIG_NAME)
            self.assertEqual(runtime.initial_prior.name, DEFAULT_INITIAL_PRIOR_NAME)
            self.assertEqual(runtime.default_config.parent.name, "cell_Luminate_BestYaml")
            self.assertEqual(runtime.fallback_config.parent.name, "Best_until_now")
            self.assertEqual(runtime.initial_prior.parents[2].name, "initial.csv_C.elegan")
            self.assertEqual(runtime.source, "development tree")

    def test_app_bundle_runtime_uses_files_inside_contents(self) -> None:
        with tempfile.TemporaryDirectory(suffix=".app") as app_directory:
            contents = Path(app_directory) / "Contents"
            runtime = discover_cell_lumen_runtime(
                {ENV_APP_CONTENTS: str(contents)},
                module_path=Path("/tmp/module.py"),
                argv0=Path("/tmp/python"),
            )

            self.assertEqual(
                runtime.binary,
                (contents / "Helpers" / executable_name("celluniverse")).resolve(),
            )
            self.assertEqual(
                runtime.default_config,
                (contents / "Resources" / "CellLumen" / "config" / DEFAULT_CONFIG_NAME).resolve(),
            )
            self.assertEqual(runtime.source, "app bundle")

    def test_environment_can_override_the_packaged_binary(self) -> None:
        runtime = discover_cell_lumen_runtime(
            {
                ENV_APP_CONTENTS: "/Applications/Cell Genesis Studio.app/Contents",
                ENV_BINARY: "/tmp/test-cell-lumen",
            },
            module_path=Path("/tmp/module.py"),
            argv0=Path("/tmp/python"),
        )

        self.assertEqual(runtime.binary, Path("/tmp/test-cell-lumen").resolve())
        self.assertEqual(runtime.source, "environment override")

    def test_default_config_passes_the_matching_initial_prior(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            contents = Path(directory) / "Cell Genesis Studio.app" / "Contents"
            initial_prior = contents / "Resources" / "CellLumen" / "config" / DEFAULT_INITIAL_PRIOR_NAME
            initial_prior.parent.mkdir(parents=True)
            initial_prior.touch()
            runtime = discover_cell_lumen_runtime(
                {ENV_APP_CONTENTS: str(contents)},
                module_path=Path("/tmp/module.py"),
                argv0=Path("/tmp/python"),
            )

            runtime.default_config.write_text("cell_lumen: {}\n")
            arguments = runtime.process_arguments(
                Path("frame.tif"),
                Path("output"),
                runtime.default_config,
                Path("cells.csv"),
            )

            self.assertEqual(arguments[-1], str(initial_prior.resolve()))

    def test_custom_config_does_not_receive_the_default_initial_prior(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            contents = Path(directory) / "Cell Genesis Studio.app" / "Contents"
            initial_prior = contents / "Resources" / "CellLumen" / "config" / DEFAULT_INITIAL_PRIOR_NAME
            initial_prior.parent.mkdir(parents=True)
            initial_prior.touch()
            runtime = discover_cell_lumen_runtime(
                {ENV_APP_CONTENTS: str(contents)},
                module_path=Path("/tmp/module.py"),
                argv0=Path("/tmp/python"),
            )

            custom = Path(directory) / "custom.yaml"
            custom.write_text("cell_lumen: {}\n")
            arguments = runtime.process_arguments(
                Path("frame.tif"),
                Path("output"),
                custom,
                Path("cells.csv"),
            )

            self.assertEqual(len(arguments), 5)

    def test_default_config_fails_when_its_initial_prior_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            contents = Path(directory) / "Cell Genesis Studio.app" / "Contents"
            runtime = discover_cell_lumen_runtime(
                {ENV_APP_CONTENTS: str(contents)},
                module_path=Path("/tmp/module.py"),
                argv0=Path("/tmp/python"),
            )

            with self.assertRaises(FileNotFoundError):
                runtime.process_arguments(
                    Path("frame.tif"),
                    Path("output"),
                    runtime.default_config,
                    Path("cells.csv"),
                )


if __name__ == "__main__":
    unittest.main()
