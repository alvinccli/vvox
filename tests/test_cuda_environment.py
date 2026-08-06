from pathlib import Path

import vvox.backend as backend


def _prepare_environment(monkeypatch, prefix: Path) -> None:
    monkeypatch.setattr(backend, "_CUDA_ENV_CONFIGURED", False)
    monkeypatch.setattr(backend.sys, "prefix", str(prefix))
    monkeypatch.delenv("CUPY_CACHE_DIR", raising=False)
    monkeypatch.delenv("CUPY_CACHE_IN_MEMORY", raising=False)


def test_named_environment_gets_environment_local_cupy_cache(monkeypatch, tmp_path):
    prefix = tmp_path / "envs" / "vammod"
    prefix.mkdir(parents=True)
    _prepare_environment(monkeypatch, prefix)
    monkeypatch.setenv("TEMP", "caller-temp")
    monkeypatch.setenv("TMP", "caller-tmp")

    backend.configure_cuda_environment()

    cache_dir = prefix / ".vvox-runtime" / "cupy-cache"
    assert Path(backend.os.environ["CUPY_CACHE_DIR"]) == cache_dir
    assert cache_dir.is_dir()
    assert not tuple(cache_dir.iterdir())
    assert "CUPY_CACHE_IN_MEMORY" not in backend.os.environ
    assert backend.os.environ["TEMP"] == "caller-temp"
    assert backend.os.environ["TMP"] == "caller-tmp"


def test_explicit_cupy_cache_settings_are_preserved(monkeypatch, tmp_path):
    prefix = tmp_path / "envs" / "vammod"
    prefix.mkdir(parents=True)
    _prepare_environment(monkeypatch, prefix)
    caller_cache = tmp_path / "caller-cache"
    monkeypatch.setenv("CUPY_CACHE_DIR", str(caller_cache))
    monkeypatch.setenv("CUPY_CACHE_IN_MEMORY", "0")

    backend.configure_cuda_environment()

    assert backend.os.environ["CUPY_CACHE_DIR"] == str(caller_cache)
    assert backend.os.environ["CUPY_CACHE_IN_MEMORY"] == "0"
    assert not (prefix / ".vvox-runtime").exists()


def test_explicit_in_memory_cache_avoids_disk_cache(monkeypatch, tmp_path):
    prefix = tmp_path / "envs" / "vammod"
    prefix.mkdir(parents=True)
    _prepare_environment(monkeypatch, prefix)
    monkeypatch.setenv("CUPY_CACHE_IN_MEMORY", "1")

    backend.configure_cuda_environment()

    temporary_cache = Path(backend.os.environ["CUPY_CACHE_DIR"])
    assert temporary_cache.is_dir()
    assert temporary_cache.name.startswith("vvox-cupy-cache-")
    assert backend.os.environ["CUPY_CACHE_IN_MEMORY"] == "1"
    assert not (prefix / ".vvox-runtime").exists()


def test_unwritable_environment_falls_back_to_in_memory_cache(monkeypatch, tmp_path):
    prefix = tmp_path / "envs" / "vammod"
    prefix.mkdir(parents=True)
    _prepare_environment(monkeypatch, prefix)
    monkeypatch.setattr(backend, "_cache_directory_is_writable", lambda path: False)

    backend.configure_cuda_environment()

    temporary_cache = Path(backend.os.environ["CUPY_CACHE_DIR"])
    assert temporary_cache.is_dir()
    assert temporary_cache.name.startswith("vvox-cupy-cache-")
    assert backend.os.environ["CUPY_CACHE_IN_MEMORY"] == "1"
