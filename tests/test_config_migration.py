"""A legacy config.yml is migrated in place, with the original kept as
config.yml.bak, also when a backup from an earlier migration is already there."""

from common.tabby_config import TabbyConfig

LEGACY_CONFIG = "network:\n  port: 5001\nlogging:\n  prompt: true\n"


def assert_migrated(config_path):
    # The migrated file loads again without being treated as legacy
    migrated = TabbyConfig()._from_file(config_path)
    assert migrated["network"]["port"] == 5001
    assert migrated["logging"]["log_prompt"] is True


def test_legacy_config_is_migrated(tmp_path):
    config_path = tmp_path / "config.yml"
    config_path.write_text(LEGACY_CONFIG, encoding="utf8")

    cfg = TabbyConfig()._from_file(config_path)

    assert cfg["network"]["port"] == 5001
    assert cfg["logging"]["log_prompt"] is True
    assert (tmp_path / "config.yml.bak").read_text(encoding="utf8") == LEGACY_CONFIG
    assert_migrated(config_path)


def test_existing_backup_is_replaced(tmp_path):
    """
    Path.rename can't overwrite a file on Windows, so an old config.yml.bak
    failed the migration, and the cleanup then deleted config.yml and moved the
    old backup into its place.
    """

    config_path = tmp_path / "config.yml"
    config_path.write_text(LEGACY_CONFIG, encoding="utf8")
    backup_path = tmp_path / "config.yml.bak"
    backup_path.write_text("network:\n  port: 1111\n", encoding="utf8")

    cfg = TabbyConfig()._from_file(config_path)

    assert cfg["network"]["port"] == 5001
    assert backup_path.read_text(encoding="utf8") == LEGACY_CONFIG
    assert_migrated(config_path)


def test_failed_backup_does_not_delete_current_config(tmp_path, monkeypatch):
    """If moving config.yml to config.yml.bak fails (e.g. PermissionError on a
    locked backup), the rollback must not unlink config.yml or overwrite it with
    the stale backup."""

    import pathlib

    config_path = tmp_path / "config.yml"
    config_path.write_text(LEGACY_CONFIG, encoding="utf8")
    backup_path = tmp_path / "config.yml.bak"
    stale_backup = "network:\n  port: 1111\n"
    backup_path.write_text(stale_backup, encoding="utf8")

    def fail_replace(self, target):
        raise PermissionError("backup file is locked")

    monkeypatch.setattr(pathlib.Path, "replace", fail_replace)

    cfg = TabbyConfig()._from_file(config_path)

    assert cfg == {}
    assert config_path.read_text(encoding="utf8") == LEGACY_CONFIG
    assert backup_path.read_text(encoding="utf8") == stale_backup
