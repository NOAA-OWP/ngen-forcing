"""
Convert a forcings engine configuration to name its region and its data sources.

Adds (or normalizes) the ``Region`` key, and writes the ``InputForcings`` and ``SuppPcp`` entries
that have a data source name by that name; entries without one stay numbers. Only those lines change,
so comments and layout are kept. Run from ``NextGen_Forcings_Engine_BMI/``::

    python convert_config_names.py BMI_NextGen_Configs/Alaska/Short_Range/hydrofabric/config.yml
    python convert_config_names.py config.yml --region CONUS -o named.yml
    python convert_config_names.py config.yml --in-place

The region comes from ``--region``, an existing ``Region`` key, the products the numbers select,
region-qualified names (``HRRR[Alaska]``) and, for NWM input (27), the ``NWM_Geogrid`` domain. All
of these must agree, and at least one must be present: a configuration of global products only
(GFS, CFSv2, ERA5) needs ``--region``. Any inconsistency is reported, with every problem found, and
nothing is written; the exit status is then 1.
"""

from __future__ import annotations

import argparse
import re
import sys
import typing
from pathlib import Path

import yaml

from NextGen_Forcings_Engine.forcing_sources import (
    TABLES,
    DataSource,
    ForcingProduct,
    Region,
    config_region,
    nwm_geogrid_region,
    product,
    resolve_numbers,
    resolve_products,
    split_region,
)

#: Keys converted, with the products their numbers select.
KEYS: dict[str, typing.Mapping[int, ForcingProduct]] = {str(key): table for key, table in TABLES.items()}


class ConversionError(ValueError):
    """The configuration is inconsistent or cannot be converted; ``problems`` lists every one found."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("\n".join(problems))
        self.problems = problems


def _key_lines(text: str, key: str) -> list[re.Match[str]]:
    return list(re.finditer(rf"^{key}[ \t]*:.*$", text, flags=re.MULTILINE))


def _flow_list(line: str, key: str) -> tuple[str, str] | None:
    """
    The text before the ``[`` of a single-line ``key: [...]`` and the text after its ``]`` (spaces and
    an optional comment), or None if the line is not one. Quotes and nested brackets are respected.
    """
    head = re.match(rf"{key}[ \t]*:[ \t]*\[", line)
    if head is None:
        return None
    depth, quote = 1, ""
    for pos in range(head.end(), len(line)):
        char = line[pos]
        if quote:
            quote = "" if char == quote else quote
        elif char in "\"'":
            quote = char
        elif char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                tail = line[pos + 1:]
                return (head.group(0)[:-1], tail) if re.fullmatch(r"[ \t]*(#.*)?", tail) else None
    return None


def _nwm_region(data: typing.Mapping[str, typing.Any]) -> Region | None:
    geogrid = data.get("NWM_Geogrid")
    if not geogrid:
        raise ValueError("missing; NWM input (InputForcings 27) needs it.")
    return nwm_geogrid_region(geogrid)


def convert(text: str, region: Region | str | None = None) -> tuple[str, list[str]]:
    """
    Return ``text`` converted to name its region and data sources, and a summary of the changes.

    ``region`` is the region given on the command line, if any. Raises ConversionError listing every
    inconsistency found.
    """
    problems: list[str] = []
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as err:
        raise ConversionError([f"Not valid YAML: {err}"]) from None
    if not isinstance(data, dict):
        raise ConversionError(["The configuration is not a YAML mapping."])

    # Locate the lines to rewrite.
    #: key -> (its line, the text before and after its ``[...]``)
    lines: dict[str, tuple[re.Match[str], tuple[str, str]]] = {}
    values: dict[str, list[typing.Any]] = {}
    for key in KEYS:
        found = _key_lines(text, key)
        if len(found) > 1:
            problems.append(f"{key} appears {len(found)} times.")
            continue
        if not found:
            if key in data:
                problems.append(f"{key} is not a top-level `{key}: [...]` line.")
            continue
        flow = _flow_list(found[0].group(0), key)
        if flow is None:
            problems.append(f"{key} must be a single-line list, `{key}: [...]`, to be converted: {found[0].group(0)!r}.")
            continue
        if not isinstance(data.get(key), list):
            problems.append(f"{key} must be a list, not {data.get(key)!r}.")
            continue
        lines[key] = (found[0], flow)
        values[key] = data[key]
    if not lines and not problems:
        problems.append("The configuration has neither InputForcings nor SuppPcp.")
    region_lines = _key_lines(text, "Region")
    if len(region_lines) > 1:
        problems.append(f"Region appears {len(region_lines)} times.")

    # Every statement of the region, with where it comes from.
    claims: list[tuple[Region, str]] = []

    def claim(source: str, get: typing.Callable[[], Region | None]) -> None:
        try:
            found = get()
        except ValueError as err:
            problems.append(f"{source}: {err}")
            return
        if found is not None:
            claims.append((found, source))

    if region is not None:
        claim("--region", lambda: Region.parse(region))
    claim("Region", lambda: config_region(data))
    for key in KEYS:
        for value in values.get(key, []):
            if isinstance(value, int) and not isinstance(value, bool):
                try:
                    found = product(key, value)
                except ValueError as err:
                    problems.append(str(err))
                    continue
                if found.region is not None:
                    claims.append((found.region, f"{key} {value} ({found.description})"))
                if found.source is DataSource.NWM_V3_RETROSPECTIVE:
                    claim("NWM_Geogrid", lambda: _nwm_region(data))
            elif isinstance(value, str):
                claim(f"{key} entry {value!r}", lambda v=value: split_region(v)[1])

    regions = {r for r, _ in claims}
    target: Region | None = None
    if len(regions) > 1:
        problems.append("The configuration covers more than one region:\n" +
                        "\n".join(f"  {r}: {source}" for r, source in claims))
    elif not regions:
        problems.append("No region can be determined from the configuration (its products are not tied to "
                        "one region); give it with --region.")
    else:
        target = regions.pop()

    # Resolve every entry for the region, and choose its new form.
    new_values: dict[str, list[str]] = {}
    numbers: dict[str, list[int]] = {}
    if target is not None:
        for key in lines:
            try:
                products = resolve_products(values[key], key, target)
            except ValueError as err:
                problems.append(str(err))
                continue
            numbers[key] = [p.number for p in products]
            new_values[key] = [p.name or str(p.number) for p in products]
    if problems:
        raise ConversionError(problems)

    # Rewrite, from the end of the text so earlier offsets stay valid.
    edits: list[tuple[int, int, str]] = []
    for key, (line, (before, after)) in lines.items():
        edits.append((line.start(), line.end(), f"{before}[{', '.join(new_values[key])}]{after}"))
    region_text = f"Region: {target}"
    if region_lines:
        edits.append((region_lines[0].start(), region_lines[0].end(), region_text))
    else:
        first = min(line.start() for line, _ in lines.values())
        edits.append((first, first, region_text + "\n"))
    out = text
    for start, end, new in sorted(edits, reverse=True):
        out = out[:start] + new + out[end:]

    # The result must select the same products, and change nothing else.
    check = yaml.safe_load(out)
    assert config_region(check) is target, "converted Region does not read back"
    for key, expected in numbers.items():
        assert resolve_numbers(check[key], key, target) == expected, f"converted {key} differs"
    assert {k: v for k, v in check.items() if k not in (*KEYS, "Region")} == \
           {k: v for k, v in data.items() if k not in (*KEYS, "Region")}, "conversion changed other keys"

    summary = [f"Region: {target}"] + [f"{key}: {values[key]} -> [{', '.join(new_values[key])}]" for key in lines]
    return out, summary


def main(argv: typing.Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("config", type=Path, help="Configuration (YAML) to convert.")
    parser.add_argument("--region", help=f"Region of the configuration: one of {', '.join(r.value for r in Region)}.")
    out = parser.add_mutually_exclusive_group()
    out.add_argument("-o", "--output", type=Path, help="Write the converted configuration here (default: stdout).")
    out.add_argument("-i", "--in-place", action="store_true", help="Overwrite the configuration.")
    args = parser.parse_args(argv)

    try:
        converted, summary = convert(args.config.read_text(), args.region)
    except ConversionError as err:
        for problem in err.problems:
            print(f"{args.config}: error: {problem}", file=sys.stderr)
        return 1
    target = args.config if args.in_place else args.output
    if target is None:
        sys.stdout.write(converted)
    else:
        target.write_text(converted)
    for line in summary:
        print(f"{args.config}: {line}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
