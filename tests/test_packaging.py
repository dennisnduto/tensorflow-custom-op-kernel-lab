import importlib.metadata
import pytest
from tf_fused_rmsnorm.loader import library_path


@pytest.mark.build
def test_metadata_and_packaged_library():
    assert importlib.metadata.version("tf-fused-rmsnorm")=="0.1.0";assert library_path().stat().st_size>0
