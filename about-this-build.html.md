# About this build

This documentation was built on **2026-12-29 19:25 UTC** from commit 14aac94 on branch master, for **ju 0.1.48** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.48) is behind the latest release on PyPI (0.1.49): `pip install ju` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 14aac941246ca630b5dbf7a29fb2a62ea959d963 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/ju             |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/ju                                                                     |
| Run          | 52595787560                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 14aac941246ca630b5dbf7a29fb2a62ea959d963 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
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

Latest release: 0.1.49, newer than the documented version (0.1.48).

## Reproduce

```bash
git clone https://github.com/i2mint/ju && cd ju
git checkout 14aac941246ca630b5dbf7a29fb2a62ea959d963
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
