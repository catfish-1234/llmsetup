"""The change journal: what llmsetup changed outside its own directory, and undoing it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llmsetup import changes
from llmsetup.cli import main
from llmsetup.util.fs import link_or_copy


def _pending():
    return changes.pending_changes()


def test_a_created_file_is_removed_by_undo(tmp_path):
    target = tmp_path / "link.gguf"
    target.write_bytes(b"weights")
    with changes.run("setup"):
        changes.created("lm_studio", target)
    results = changes.undo(_pending())
    assert [r["status"] for r in results] == ["undone"]
    assert not target.exists()
    assert _pending() == []


def test_a_file_edited_since_is_kept_unless_forced(tmp_path):
    target = tmp_path / "model.json"
    target.write_text("{}")
    with changes.run("setup"):
        changes.created("jan", target)
    target.write_text('{"edited": true}')
    assert changes.undo(_pending())[0]["status"] == "kept"
    assert target.exists()
    # Kept changes stay pending, so they can be forced later.
    assert changes.undo(_pending(), force=True)[0]["status"] == "undone"
    assert not target.exists()


def test_a_created_folder_goes_only_once_empty(tmp_path):
    folder = tmp_path / "models" / "qwen3-8b"
    folder.mkdir(parents=True)
    stray = folder / "user-notes.txt"
    stray.write_text("mine")
    with changes.run("setup"):
        changes.created_dir("jan", folder)
    assert changes.undo(_pending())[0]["status"] == "kept"
    stray.unlink()
    assert changes.undo(_pending())[0]["status"] == "undone"
    assert not folder.exists()


def test_an_edited_config_is_restored_from_its_backup(tmp_path):
    config = tmp_path / "opencode.json"
    config.write_text('{"theme": "dark"}')
    with changes.run("connect"):
        backup = changes.backup_before_edit(config)
        config.write_text('{"theme": "dark", "provider": {}}')
        changes.modified("opencode", config, backup)
    assert changes.undo(_pending())[0]["status"] == "undone"
    assert config.read_text() == '{"theme": "dark"}'


def test_a_config_llmsetup_created_is_removed_and_an_edited_one_kept(tmp_path):
    fresh = tmp_path / "new.yml"
    with changes.run("connect"):
        fresh.write_text("model: x\n")
        changes.modified("aider", fresh, None)
    assert changes.undo(_pending(), dry_run=True)[0]["status"] == "undone"
    assert fresh.exists() and len(_pending()) == 1
    assert changes.undo(_pending())[0]["status"] == "undone"
    assert not fresh.exists()

    edited = tmp_path / "edited.json"
    edited.write_text("{}")
    with changes.run("connect"):
        backup = changes.backup_before_edit(edited)
        edited.write_text('{"a": 1}')
        changes.modified("zed", edited, backup)
    edited.write_text('{"a": 1, "user": true}')
    outcome = changes.undo(_pending())[0]
    assert outcome["status"] == "kept" and str(backup) in outcome["note"]
    assert json.loads(edited.read_text()) == {"a": 1, "user": True}


def test_link_or_copy_moves_an_unrelated_file_aside_and_undo_puts_it_back(tmp_path):
    source = tmp_path / "store.gguf"
    source.write_bytes(b"llmsetup weights")
    destination = tmp_path / "lmstudio" / "model.gguf"
    destination.parent.mkdir()
    destination.write_bytes(b"the user's own download")

    with changes.run("export"):
        _method, path = link_or_copy(source, destination)
        changes.created("lm_studio", path)
    assert destination.read_bytes() == b"llmsetup weights"
    aside = destination.with_name("model.gguf.llmsetup-backup")
    assert aside.read_bytes() == b"the user's own download"

    changes.undo(_pending())
    assert destination.read_bytes() == b"the user's own download"
    assert not aside.exists()
    assert source.read_bytes() == b"llmsetup weights"


def test_an_ollama_model_is_removed_through_ollama():
    removed = []
    with changes.run("export"):
        changes.ollama_model("llmsetup-qwen3-8b")
    results = changes.undo(_pending(), ollama_rm=lambda name: removed.append(name) or True)
    assert removed == ["llmsetup-qwen3-8b"] and results[0]["status"] == "undone"


def test_a_dry_run_changes_nothing(tmp_path):
    target = tmp_path / "link.gguf"
    target.write_bytes(b"x")
    with changes.run("setup"):
        changes.created("jan", target)
    assert changes.undo(_pending(), dry_run=True)[0]["status"] == "undone"
    assert target.exists() and len(_pending()) == 1


def test_modified_file_restores_through_unchanged_symlinked_parent(tmp_path):
    actual = tmp_path / "actual"
    actual.mkdir()
    parent_link = tmp_path / "linked"
    try:
        parent_link.symlink_to(actual, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is unavailable")
    target = parent_link / "config.json"
    target.write_text("updated")
    backup = tmp_path / "backup"
    backup.write_text("before")
    with changes.run("connect"):
        changes.modified("tool", target, backup)

    assert changes.undo(_pending(), force=True)[0]["status"] == "undone"
    assert target.read_text() == "before"


def test_undo_does_not_follow_a_replaced_parent_symlink(tmp_path):
    original = tmp_path / "original"
    original.mkdir()
    target = original / "config.json"
    target.write_text("llmsetup")
    with changes.run("connect"):
        backup = changes.backup_before_edit(target)
        target.write_text("updated")
        changes.modified("tool", target, backup)

    moved = tmp_path / "moved"
    original.rename(moved)
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        target.parent.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is unavailable")
    result = changes.undo(_pending(), force=True)[0]
    assert result["status"] == "kept"
    assert not (outside / "config.json").exists()
    assert backup.read_text() == "llmsetup"


def test_undo_keeps_type_replacements_even_with_force(tmp_path):
    created_file = tmp_path / "created-file"
    created_file.write_text("llmsetup file")
    with changes.run("setup"):
        changes.created("tool", created_file)
    created_file.unlink()
    created_file.mkdir()
    assert changes.undo(_pending(), force=True)[0]["status"] == "kept"
    assert created_file.is_dir()

    created_folder = tmp_path / "created-folder"
    created_folder.mkdir()
    with changes.run("setup"):
        changes.created_dir("tool", created_folder)
    created_folder.rmdir()
    created_folder.write_text("user file")
    assert changes.undo(_pending(), force=True)[0]["status"] == "kept"
    assert created_folder.read_text() == "user file"


def test_modified_file_replaced_by_directory_is_kept_even_with_force(tmp_path):
    target = tmp_path / "config.json"
    target.write_text("before")
    with changes.run("connect"):
        backup = changes.backup_before_edit(target)
        target.write_text("after")
        changes.modified("tool", target, backup)

    target.unlink()
    target.mkdir()
    assert changes.undo(_pending(), force=True)[0]["status"] == "kept"
    assert target.is_dir() and backup.read_text() == "before"


def test_modified_backup_dry_run_preserves_both_files(tmp_path):
    target = tmp_path / "config.json"
    target.write_text("after")
    backup = tmp_path / "backup"
    backup.write_text("before")
    with changes.run("connect"):
        changes.modified("tool", target, backup)

    assert changes.undo(_pending(), dry_run=True)[0]["status"] == "undone"
    assert target.read_text() == "after" and backup.read_text() == "before"


def test_failed_restore_stays_pending_and_does_not_stop_other_undo(tmp_path, monkeypatch):
    damaged, independent = tmp_path / "damaged", tmp_path / "independent"
    damaged.write_text("updated")
    backup = tmp_path / "backup"
    backup.write_text("original")
    with changes.run("connect"):
        independent.write_text("llmsetup")
        changes.created("tool", independent)
        changes.modified("tool", damaged, backup)

    copy2 = changes.shutil.copy2

    def fail_restore(source, destination, *args, **kwargs):
        if Path(source) == backup:
            raise OSError("simulated restore failure")
        return copy2(source, destination, *args, **kwargs)

    monkeypatch.setattr(changes.shutil, "copy2", fail_restore)
    results = changes.undo(_pending())
    assert [result["status"] for result in results] == ["failed", "undone"]
    assert not independent.exists()
    pending = changes.pending_changes()
    assert [change["path"] for change in pending] == [str(damaged)]
    assert damaged.read_text() == "updated" and backup.read_text() == "original"


def test_failed_restore_defers_older_same_path_and_parent_but_not_unrelated(tmp_path, monkeypatch):
    parent = tmp_path / "models"
    parent.mkdir()
    goose = parent / "config.json"
    backup = tmp_path / "backup"
    independent = tmp_path / "independent"
    with changes.run("setup"):
        changes.created_dir("tool", parent)
        goose.write_bytes(b"new Goose config")
        changes.modified("goose", goose, None)
        backup.write_bytes(goose.read_bytes())
        goose.unlink()
        independent.write_text("created")
        changes.created("tool", independent)
        changes.record("modified", "goose", path=str(goose), backup=str(backup), fingerprint=None)

    copy2 = changes.shutil.copy2

    def fail_restore(source, destination, *args, **kwargs):
        if Path(source) == backup:
            raise OSError("simulated restore failure")
        return copy2(source, destination, *args, **kwargs)

    monkeypatch.setattr(changes.shutil, "copy2", fail_restore)
    results = changes.undo(_pending())
    assert [item["status"] for item in results] == ["failed", "undone", "kept", "kept"]
    pending_paths = [item.get("path") for item in changes.pending_changes()]
    assert pending_paths == [str(parent), str(goose), str(goose)]
    assert not independent.exists() and not goose.exists() and backup.read_bytes() == b"new Goose config"
    monkeypatch.setattr(changes.shutil, "copy2", copy2)
    assert all(item["status"] in ("undone", "already") for item in changes.undo(_pending()))
    assert not goose.exists() and not parent.exists()
    assert changes.pending_changes() == []


def test_failed_restore_defers_older_aliased_path_and_retry_finishes(tmp_path, monkeypatch):
    actual = tmp_path / "models"
    actual.mkdir()
    alias = tmp_path / "linked"
    try:
        alias.symlink_to(actual, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is unavailable")

    original = actual / "config.json"
    original.write_text("original")
    independent = tmp_path / "independent"
    independent.write_text("created")
    with changes.run("setup"):
        changes.created("tool", original)
        changes.created("tool", independent)
        backup = changes.backup_before_edit(alias / original.name)
        (alias / original.name).write_text("updated")
        changes.modified("tool", alias / original.name, backup)

    copy2 = changes.shutil.copy2

    def fail_restore(source, destination, *args, **kwargs):
        if Path(source) == backup:
            raise OSError("simulated restore failure")
        return copy2(source, destination, *args, **kwargs)

    monkeypatch.setattr(changes.shutil, "copy2", fail_restore)
    results = changes.undo(_pending())
    assert [result["status"] for result in results] == ["failed", "undone", "kept"]
    assert not independent.exists()
    assert original.read_text() == "updated" and backup.read_text() == "original"
    assert [change["path"] for change in changes.pending_changes()] == [str(original), str(alias / original.name)]

    monkeypatch.setattr(changes.shutil, "copy2", copy2)
    results = changes.undo(_pending())
    assert [result["status"] for result in results] == ["undone", "undone"]
    assert not original.exists() and changes.pending_changes() == []


def test_moved_aside_symlink_backup_is_rejected(tmp_path):
    target = tmp_path / "original"
    aside = tmp_path / "aside"
    try:
        aside.symlink_to(tmp_path / "missing")
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is unavailable")
    with changes.run("export"):
        changes.moved_aside(target, aside)
    assert changes.undo(_pending())[0]["status"] == "failed"
    assert not target.exists() and not target.is_symlink()
    assert aside.is_symlink()



def test_jan_registration_is_fully_undone(tmp_path, monkeypatch, catalog):
    from llmsetup.interop import jan
    from llmsetup.types import RuntimeConfig

    monkeypatch.setenv("JAN_DATA_DIR", str(tmp_path / "jan"))
    (tmp_path / "jan" / "models").mkdir(parents=True)
    gguf = tmp_path / "store" / "qwen3-8b-Q4_K_M.gguf"
    gguf.parent.mkdir()
    gguf.write_bytes(b"GGUF" + b"\0" * 64)
    config = RuntimeConfig(runtime="llamacpp", model_id="qwen3-8b", quant="Q4_K_M", context_tokens=8192)

    with changes.run("export"):
        record = jan.register_in_jan(catalog.require("qwen3-8b"), gguf, config)
    assert record["ok"]
    assert {c["kind"] for c in _pending()} == {"created_dir", "created", "modified"}

    changes.undo(_pending())
    assert list((tmp_path / "jan" / "models").iterdir()) == []
    assert gguf.exists()


class TestCommands:
    def _two_runs(self, tmp_path):
        first, second = tmp_path / "first.txt", tmp_path / "second.txt"
        for path, command in ((first, "setup"), (second, "export")):
            path.write_text(command)
            with changes.run(command):
                changes.created("jan", path)
        return first, second

    def test_undo_reverses_only_the_newest_run(self, tmp_path):
        first, second = self._two_runs(tmp_path)
        assert main(["undo"]) == 0
        assert first.exists() and not second.exists()
        assert main(["undo"]) == 0
        assert not first.exists()

    def test_undo_all_and_dry_run(self, tmp_path):
        first, second = self._two_runs(tmp_path)
        assert main(["undo", "--all", "--dry-run"]) == 0
        assert first.exists() and second.exists()
        assert main(["undo", "--all"]) == 0
        assert not first.exists() and not second.exists()

    def test_changes_lists_runs_as_json(self, tmp_path, capsys):
        self._two_runs(tmp_path)
        assert main(["changes", "--json"]) == 0
        history = json.loads(capsys.readouterr().out)
        assert [group["command"] for group in history] == ["export", "setup"]
        assert all(group["pending"] == 1 for group in history)

    def test_undo_of_an_unknown_run_says_where_to_look(self, capsys):
        assert main(["undo", "--run", "nope"]) == 1
        assert "llmsetup changes" in capsys.readouterr().err


@pytest.fixture(autouse=True)
def _no_active_run():
    """Each test starts outside any run, as a fresh process would."""
    changes._current = None
    yield
    changes._current = None
