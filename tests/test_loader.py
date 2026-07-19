import pytest
from tf_fused_rmsnorm.build_info import doctor
from tf_fused_rmsnorm.errors import CustomOpLoadError
from tf_fused_rmsnorm.loader import library_path, load_library


@pytest.mark.unit
def test_clean_load_and_doctor():
    assert library_path().is_file();assert load_library() is load_library();report=doctor();assert report["operation_loadable"] and report["cpu_kernel"]


@pytest.mark.unit
def test_missing_library_error_is_actionable(monkeypatch, tmp_path):
    import tf_fused_rmsnorm.loader as loader

    monkeypatch.setattr(loader.resources, "files", lambda _package: tmp_path)
    with pytest.raises(CustomOpLoadError, match="platform wheel or rebuild"):
        loader.library_path()
