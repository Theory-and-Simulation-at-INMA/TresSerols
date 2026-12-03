"""The Python package and the compiled library report the same version."""

import tres_serols
from tres_serols import _core


def test_package_and_library_versions_agree():
    assert tres_serols.__version__ == _core.library_version()
