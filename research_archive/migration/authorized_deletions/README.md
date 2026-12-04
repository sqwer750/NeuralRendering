# 授权删除记录

按用户指示删除的归档载荷，以及这些删除对 `retention_verification.json` / `inventory.jsonl` 保留声明的影响。

机器可读汇总见 [deletion_record.json](deletion_record.json)。

## 删除清单

### B_20261125 — 2026-11-25

三份与主线 100% 重复的隔离发布校验工程副本，删除前已逐字节核验。

| 路径 | 文件数 | 字节 |
|---|---:|---:|
| `output/v14/isolated_project_release_check/` | 266 | 3,790,739,808 |
| `research_archive/migration/build_diagnostics_preserved/isolated_project/` | 265 | 3,790,733,415 |
| `research_archive/migration/build_diagnostics_preserved/isolated_project_final/` | 266 | 3,790,738,165 |
| **合计** | **797** | **11,372,211,388** |

- 删除前核验：每份 121 个大于 64KB 的文件（各 3.53 GiB）SHA-256 与主线同路径文件完全一致，0 不一致。
- 另有 113 个与主线同名但内容不同的旧版源码（483 KB），已保留在 [B_20261125/unique_sources/](B_20261125/unique_sources/)。
- 完整文件清单（路径/字节/mtime）：[B_20261125/manifest.csv](B_20261125/manifest.csv)。
- 不属于 `inventory.jsonl` 的迁移前载荷清单，因此不影响保留声明。

### C_20261126 — 2026-11-26

旧 Unity Player 构建、失败与被取代的构建。

| 路径 | 文件数 | 字节 | 影响 inventory 条目 |
|---|---:|---:|---:|
| `research_archive/original_layout/output/v14_pcss_comparison_20261010/` | 764 | 2,530,120,649 | 764 |
| `research_archive/original_layout/output/v14_performance_20261010/` | 384 | 1,237,067,943 | 384 |
| `research_archive/migration/build_diagnostics_preserved/demo_player003/` | 308 | 199,186,535 | 0 |
| `research_archive/migration/build_diagnostics_preserved/demo_player005/` | 309 | 199,363,523 | 0 |
| `research_archive/migration/failed_builds/` | 1,238 | 682,633,905 | 0 |
| `research_archive/migration/superseded_builds/` | 971 | 542,039,922 | 0 |
| **合计** | **3,974** | **5,390,412,477** | **1,148** |

- 前两项共 1,148 个文件（3,767,188,592 字节）原属迁移前载荷保留清单，全部 `verified=true`。
  其原始 `path`/`bytes`/`sha256` 已导出到 [C_20261126/inventory_C1_C2_subset.jsonl](C_20261126/inventory_C1_C2_subset.jsonl)。
- 完整文件清单：[C_20261126/manifest.csv](C_20261126/manifest.csv)；
  影响说明：[C_20261126/impact_note.txt](C_20261126/impact_note.txt)。

## 对保留声明的影响

| 口径 | 文件数 | 字节 |
|---|---:|---:|
| 迁移时校验（`retention_verification.json` 原始字段） | 95,946 | 34,510,599,485 |
| 2026-11-26 授权删除 | −1,148 | −3,767,188,592 |
| **当前保留（实测）** | **94,798** | **30,743,410,893** |

2026-11-26 实测：`inventory.jsonl` 全部 95,946 条中，缺失 1,148 条且全部对应 C 档删除；
其余 94,798 条 `retained_path` 全部存在于磁盘。

`research_archive/README.md` 与 `neural_shadow/docs/validation.md` 的对应表述已同步更新。

## 两点说明

1. **迁移路径回执未改写**：`path_map.json`、`migration/final_diagnostics_moves.json`、
   `migration/remaining_moves.json` 记录的是迁移时的 source→target 移动事实。
   其中目标指向上述已删目录的条目属历史回执，不代表当前存在。
2. **校验脚本未改动**：`migration/tools/verify_retention.py` 不含授权删除排除逻辑。
   重新运行它会把这 1,148 条报告为 `missing`（`passed=false`），并重写
   `retention_verification.json`、`inventory.jsonl` 与 `path_map.json`。
   如需重新验证当前保留状态，应先让该脚本读取本目录记录，把这些条目计为 `authorized_deleted`。

## 仓库体积变化

| 时间点 | 体积 (GiB) |
|---|---:|
| 2026-11-25 分析开始 | 83.388 |
| 2026-11-25 删除 B 档后 | 72.797 |
| 2026-11-26 删除 C 档后 | **67.778** |

累计回收 15.61 GiB。
