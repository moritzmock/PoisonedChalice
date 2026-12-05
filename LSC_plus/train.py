"""Train the LSC+ configuration reported in the paper.

This entry point fixes the architectural choices that distinguish LSC+ from
the baseline LSC. All ordinary LSC arguments, such as ``--language`` and
``--output-dir``, remain available.
"""

from __future__ import annotations

import sys

from LSC.membership_lora import main as train_lsc


LSC_PLUS_ARGUMENTS = [
    "--max-length", "1024",
    "--truncation-strategy", "head-tail",
    "--target-modules",
    "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    "--lora-rank", "8",
    "--epochs", "3",
]


def main(argv: list[str] | None = None) -> int:
    supplied = list(sys.argv[1:] if argv is None else argv)
    # Put the paper settings last so repeated command-line flags cannot silently
    # turn this convenience entry point into a different LSC variant.
    return train_lsc(supplied + LSC_PLUS_ARGUMENTS)


if __name__ == "__main__":
    raise SystemExit(main())
