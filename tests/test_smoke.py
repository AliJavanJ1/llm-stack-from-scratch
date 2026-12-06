"""Smoke tests verifying package layout and subpackage imports."""

import importlib
import unittest

SUBPACKAGES = [
    "llm_stack",
    "llm_stack.tokenizer",
    "llm_stack.model",
    "llm_stack.kernels",
    "llm_stack.distributed",
    "llm_stack.scaling",
    "llm_stack.data",
    "llm_stack.posttrain",
]


class TestPackageImports(unittest.TestCase):
    def test_subpackages_importable(self) -> None:
        for module_name in SUBPACKAGES:
            module = importlib.import_module(module_name)
            self.assertIsNotNone(module)


if __name__ == "__main__":
    unittest.main()
