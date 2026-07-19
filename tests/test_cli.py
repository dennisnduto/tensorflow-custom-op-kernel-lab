import json
import pytest
from tf_fused_rmsnorm.cli import main


@pytest.mark.integration
def test_doctor_demo_verify(capsys,tmp_path):
    assert main(["doctor"])==0;assert json.loads(capsys.readouterr().out)["operation_loadable"]
    assert main(["demo","--batch","1","--sequence","2","--hidden","3"])==0
    assert main(["verify","--output",str(tmp_path)])==0;assert (tmp_path/"verification.json").is_file()
