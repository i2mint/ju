# About this build

This documentation was built on **2026-12-23 17:16 UTC** from commit fd8769c on branch master, for **ju 0.1.47** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.47) is behind the latest release on PyPI (0.1.48): `pip install ju` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | fd8769ccf9c46c8a089b64fe6fa0879bf748df42 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/ju             |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/ju                                                                     |
| Run          | 51391707153                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | fd8769ccf9c46c8a089b64fe6fa0879bf748df42 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.31  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                           |
|---------------|---------------------------|
| theme         | auto (Sphinx theme furo)  |
| accent        | #5a479a                   |
| api_generator | autosummary               |
| ignore        | tests/, scrap/, examples/ |
| agent_outputs | true                      |
| aggregates    | md                        |
| ai_artifacts  | true                      |

## Package on PyPI

Latest release: 0.1.48, newer than the documented version (0.1.47).

## Reproduce

```bash
git clone https://github.com/i2mint/ju && cd ju
git checkout fd8769ccf9c46c8a089b64fe6fa0879bf748df42
pip install "epythet==0.2.31"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
