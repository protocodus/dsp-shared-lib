"""ProtocodusDSP.Index: the README's "In the library" table names every
header under Source/ProtocodusDSP, and every file it names exists, so the
index always says exactly what the library holds."""

import pathlib
import re
import sys


def main(root: pathlib.Path) -> int:
    readme = (root / "README.md").read_text(encoding="utf-8")
    match = re.search(r"^## In the library\n(.*?)^## ", readme, re.S | re.M)
    if not match:
        print("README.md has no '## In the library' section")
        return 1
    listed = set(re.findall(r"^\| `([^`]+\.h)` \|", match.group(1), re.M))
    source = root / "Source" / "ProtocodusDSP"
    present = {p.relative_to(source).as_posix() for p in source.rglob("*.h")}
    problems = [f"not in the README index: {p}" for p in sorted(present - listed)]
    problems += [f"in the README index but missing: {p}" for p in sorted(listed - present)]
    for problem in problems:
        print(problem)
    if not problems:
        print(f"ProtocodusDSP.Index: {len(present)} headers, all indexed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")))
