# Commit identifiers recorded in the results

Every run's `config.json` records the commit of the code that trained it (`provenance.git_commit`), and every
result file records the commit of the code that analysed it (`analysis_provenance.git_commit`). Those identifiers
were written at the time and are left unchanged. Some of them name commits from the original working history,
which was replayed onto this repository's history before publication, so they are not commits of this
repository. The replay changed one file: it removed a block of ignore rules for local editor and tool
directories from `.gitignore`. Every other file, every commit message, author and author date is unchanged. One
original commit, whose only change was removing that block, has no counterpart.

| Recorded commit | Commit in this repository | Used for |
|---|---|---|
| `b87357cdfddf41fae6d8a592f68975131ea41cf9` | `f0c18c8ff74f6a62b3741139e675997f375c2e74` | training the 44 control runs (`results/controls-2026-12/runs/*/config.json`); analysis of the November runs (`results/legacy-2026-11/*.json`) |
| `ddec633a65e7941715c386e090f92d2482c712b6` | `35434b1a43cbb85862c4c2af8ae22a370cc712f7` | |
| `444e54b35ab87602adc14103bb91aab41456f006` | `d1eff8ffedf49d15045ff8e2e5bce45751ff5d51` | analysis of the control runs (`results/controls-2026-12/*.json`) |
| `08711ae14fca40ceeaa831dbf5034065a9f8caa0` | `166a9eece49f51528c4fa4fd75e1351d18b76a70` | |
| `c8127ed37c0e9d850a2dd0adae77724e1f77aa8b` | `0e03652e5b4992f48b1b9c229d1d106c4cff9a6f` | |
| `836fb4c464d424717ca6253821d9e979956086f5` | `5fa4ce5271ba8480e6848165e5f4b0cee800a3e3` | |
| `28eef4dae869ec627a1f6b7770b7be9672c10cee` | `2f7d590e5774a2fa95e3312996c10b610a249e5d` | |
| `fe3a29383ea58f6cfc1d26d5d8cd651cf9620b46` | `5374abf3735b8e240cad95df5a92d733660f7af5` | |
| `dae0fe93ee035b4b9161409053950dbc1a78ac50` | none (only removed the ignore block) | |

The November runs were trained before commit identifiers were recorded; their configs say so (`"legacy": true`).

## Checking that the code is the same

Git identifies directory contents by hash, so the code of a recorded commit can be compared with its counterpart
without the original history. The training and analysis code (the paths whose state decides
`provenance.git_dirty`: `src`, `scripts`, `pyproject.toml`, `uv.lock`) has these hashes in both:

| Path | at `b87357c` and at `f0c18c8` | at `444e54b` and at `d1eff8f` |
|---|---|---|
| `src` | `6cb932ecdb50a4608124d8eaa1c6a3d51c1b489e` | `c93cdf352b90b5e04b55260f03be9e325a553ce4` |
| `scripts` | `3a4b4c9cb724c4d3ef24ba893c2a1d0fc67a1278` | `466faf937654a739cb356441ee77bcfcc2387a43` |
| `pyproject.toml` | `2f57e457e2716e885c43f4bd02902dc73ce6c524` | `2f57e457e2716e885c43f4bd02902dc73ce6c524` |
| `uv.lock` | `aed074dc375322f0f6c578a55f3706f17853f714` | `aed074dc375322f0f6c578a55f3706f17853f714` |

To check, run for example `git rev-parse f0c18c8:src` and compare with the table.
