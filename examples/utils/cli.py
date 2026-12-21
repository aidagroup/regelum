"""Command line of the examples.

Every example declares its options as a frozen dataclass and parses them with
:func:`parse`::

    @dataclass(frozen=True)
    class Options:
        \"\"\"Run the three-wheeled robot parking example.\"\"\"

        steps: int = 800
        \"\"\"Number of ticks.\"\"\"

    def main() -> None:
        options = cli.parse(Options)

``tyro`` turns the fields into flags (``steps`` becomes ``--steps``,
``total_steps`` becomes ``--total-steps``), the class docstring into the help
text and the field docstrings into the help of each flag.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

import tyro

T = TypeVar("T")


def parse(options: type[T], *, args: Sequence[str] | None = None) -> T:
    """Parse the command line (or ``args``) into an instance of ``options``."""
    return tyro.cli(options, args=args)
