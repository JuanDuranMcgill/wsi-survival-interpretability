"""The paper's own analysis code, for the tests that check the package gives the paper's answers.

That code lives in the paper's repository (analysis/). Where it is absent, as in the package's own repository, those
tests skip. Where it is present, an import error still fails the test."""
import importlib
import importlib.util

import pytest


def paper_module(name):
    if importlib.util.find_spec("analysis") is None:
        pytest.skip("compares with the paper's analysis code, which is in the paper's repository")
    return importlib.import_module(name)
