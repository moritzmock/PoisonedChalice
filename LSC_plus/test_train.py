import unittest
from unittest.mock import patch

from LSC_plus import train


class LSCPlusEntryPointTests(unittest.TestCase):
    def test_paper_configuration_cannot_be_overridden(self):
        captured = []
        with patch.object(train, "train_lsc", side_effect=lambda argv: captured.extend(argv) or 0):
            self.assertEqual(train.main(["--max-length", "32", "--epochs", "99"]), 0)
        self.assertEqual(captured[-2:], ["--epochs", "3"])
        self.assertEqual(captured[-10:-8], ["--max-length", "1024"])


if __name__ == "__main__":
    unittest.main()
