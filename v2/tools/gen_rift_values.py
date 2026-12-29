"""Writes v2/engine/rift/rift_values.hpp from the tables of v2/data/rift/rules.toml.

The rules file has some 450 numbers. The C++ struct that holds them, and the list of their names
that the loader reads by, follow from the file, so they are written by this script and not by hand.

    python v2/tools/gen_rift_values.py            # rewrite the header after a change of the file's keys
    python v2/tools/gen_rift_values.py --check    # exit code 1 when the header is out of step
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "data" / "rift" / "rules.toml"
HEADER = ROOT / "engine" / "rift" / "rift_values.hpp"
NOTES = {"provenance", "source"}
# A group whose name ends so is the part of another group that has a weaker provenance.
SUFFIXES = ("_assumed", "_simplified")


def struct_name(group: str) -> str:
    return "".join(part.capitalize() for part in group.split("_")) + "Values"


def member_of(group: str) -> str:
    for suffix in SUFFIXES:
        group = group.removesuffix(suffix)
    return group


def main() -> int:
    rules = tomllib.loads(RULES.read_text(encoding="utf-8"))
    structs: dict[str, list[tuple[str, int]]] = {}
    keys: list[str] = []
    lists: dict[str, list[str]] = {}
    for group, table in rules.items():
        nested = all(isinstance(v, dict) for v in table.values())
        name = member_of(group)
        if name in structs and name != next(reversed(structs)):
            raise SystemExit(f"[{group}] must stand right after the group it belongs to")
        members = structs.setdefault(name, [])
        if nested:  # monster and role: one struct, an array of them
            lists[name] = list(table)
            shapes = {tuple(k for k in t if k not in NOTES) for t in table.values()}
            if len(shapes) != 1:
                raise SystemExit(f"the tables of [{group}.*] do not all have the same keys in the same order")
            members += [(k, 0) for k in shapes.pop()]
            keys += [f"{group}.{entry}.{k}" for entry, t in table.items() for k in t if k not in NOTES]
            continue
        for key, value in table.items():
            if key in NOTES:
                continue
            if isinstance(value, list):
                members.append((key, len(value)))
                keys += [f"{group}.{key}.{i}" for i in range(len(value))]
            else:
                members.append((key, 0))
                keys.append(f"{group}.{key}")

    text = ["// Written by v2/tools/gen_rift_values.py from v2/data/rift/rules.toml, which says what each number",
            "// means and where it comes from. Do not edit by hand.",
            "#pragma once", "", "#include <array>", "#include <cstddef>", "#include <cstdint>", "#include <string_view>",
            "#include <type_traits>", "", "namespace lanesim {", ""]
    for name, members in structs.items():
        text.append(f"struct {struct_name(name)} {{")
        for key, length in members:
            kind = f"std::array<std::int32_t, {length}>" if length else "std::int32_t"
            text.append(f"    {kind} {key};")
        text.append("};")
    text += ["", "struct RiftValues {"]
    for name in structs:
        kind = struct_name(name)
        text.append(f"    std::array<{kind}, {len(lists[name])}> {name};" if name in lists else f"    {kind} {name};")
    text += ["};", ""]
    text.append("// The name of every number, in the order in which RiftValues holds them. RiftValues has nothing")
    text.append("// but 32-bit integers in it, so number i of the struct is the one that name i describes.")
    text.append(f"inline constexpr std::size_t RIFT_VALUE_COUNT = {len(keys)};")
    text.append("inline constexpr std::array<std::string_view, RIFT_VALUE_COUNT> RIFT_KEYS{")
    text += [f'    "{key}",' for key in keys]
    text += ["};", "static_assert(sizeof(RiftValues) == RIFT_VALUE_COUNT * sizeof(std::int32_t));",
             "static_assert(std::is_trivially_copyable_v<RiftValues> && std::is_standard_layout_v<RiftValues>);", "",
             "}  // namespace lanesim", ""]
    wanted = "\n".join(text)
    if "--check" in sys.argv:
        same = HEADER.exists() and HEADER.read_text(encoding="utf-8") == wanted
        print("the header is in step" if same else "the header is out of step: run v2/tools/gen_rift_values.py")
        return 0 if same else 1
    HEADER.write_text(wanted, encoding="utf-8", newline="\n")
    print(f"{len(keys)} values in {len(structs)} groups")
    return 0


if __name__ == "__main__":
    sys.exit(main())
