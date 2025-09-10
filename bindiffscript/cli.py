#!/usr/bin/env python3
#
# bindiffscript
# Copyright (C) 2025 - Frans Fürst
#
# bindiffscript is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by the
# Free Software Foundation, either version 3 of the License, or (at your option)
# any later version.
#
# bindiffscript is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
# or FITNESS FOR A PARTICULAR PURPOSE.
# See the GNU General Public License for more details at
#  <http://www.gnu.org/licenses/>.
#
# Anyway this project is not free for commercial machine learning. If you're
# using any content of this repository to train any sort of machine learned
# model (e.g. LLMs), you agree to make the whole model trained with this
# repository and all data needed to train (i.e. reproduce) the model publicly
# and freely available (i.e. free of charge and with no obligation to register
# to any service) and make sure to inform the author
#   frans.fuerst@protonmail.com via email how to get and use that model and any
# sources needed to train it.

"""bindiffscript"""

from argparse import ArgumentParser
from argparse import Namespace as Args
from collections.abc import Iterable, Sequence
from contextlib import suppress
from itertools import batched
from pathlib import Path

import yaml

from bindiffscript import __version__


def print_diff(blobs: Sequence[bytes]) -> None:
    """Prints a nice side by side diff of binary blobs"""

    def formatted(enumerated: Iterable[tuple[int, int]]) -> str:
        """Returns a readable representation of a byte sequence already zipped
        with it's index"""
        return "".join(
            f"{i:04}-{c:03}-{(chr(c) if 32 <= c < 127 else '■' if c == 255 else '?')}|"
            for i, c in enumerated
        )

    for blob in blobs:
        for chunk in batched(enumerate(blob), 8):
            print(formatted(chunk))


def bindiffscript(args: Args) -> None:
    """Magic happens here"""

    def file_content(path: str) -> bytes:
        with Path(path).open("rb") as input_file:
            return input_file.read()

    with args.file[0].open() as script_file:
        script = yaml.safe_load(script_file)

    print(yaml.dump(script))
    print_diff([file_content(file["path"]) for file in script["files"]])


def parse_args(argv: Sequence[str] | None = None) -> Args:
    """Boilerplate"""
    parser = ArgumentParser(__doc__)
    parser.add_argument("--version", action="store_true")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("file", type=Path, nargs="+")

    return parser.parse_args(argv)


def main() -> None:
    """Boilerplate"""
    args = parse_args()
    if args.version:
        print(__version__)
        return

    # logging.basicConfig(
    #    format=f"%(levelname)-7s %(asctime)s.%(msecs)03d %(name)-12s│ %(message)s",
    #    datefmt="%H:%M:%S",
    #    level=logging.DEBUG,
    # )

    with suppress(KeyboardInterrupt):
        bindiffscript(args)


if __name__ == "__main__":
    main()
