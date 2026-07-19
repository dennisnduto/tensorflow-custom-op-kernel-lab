import tensorflow as tf


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: requires CUDA build and hardware")


@pytest.fixture(autouse=True)
def deterministic_seed():
    tf.random.set_seed(1234)
