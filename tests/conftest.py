import pytest

from xauusd.synthetic import make_demo_bundle


@pytest.fixture(scope="session")
def demo_bundle(tmp_path_factory):
    return make_demo_bundle(tmp_path_factory.mktemp("replay") / "bundle")
