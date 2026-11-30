# 成员 A 交接文档：数据与树模型基线

ECBM E4060 Final Project · 成员 A（数据 + RF / LightGBM）· 更新日期 2026-11-30

这份文档说明 A 做了什么、交出去的文件怎么用，以及 B、C 接下来要注意什么。字段的完整定义见同目录的 `README.md`。

## 1. 一句话总结

- **实验 1（复现 Xia 2022）**：用作者公开的数据复现了跨研究矩阵。LightGBM 和论文 Table 5 平均只差 0.03（CTRP、GDSC 两行）。
- **实验 2（扩展数据）**：6 个药敏研究（GDSC2、CTRPv2、PRISM、gCSI、CCLE、NCI60）统一成同一套细胞系 ID 和药物 ID，已经可以直接用于 TxGemma 和跨研究评估。
- **给 C 的数据表已备好**：每个预测目标一张表（AAC、ln(IC50) 各一张），每条记录有唯一、稳定的 `record_id`。C 冻结名单后，A 的 LightGBM 直接按名单预测。交付内容和待定事项写在 `CONTRACT.md`。
- **预训练清单已备好**：TDC 里 GDSC1 + GDSC2 的全部药-细胞对，已换成项目 ID，供核查 TxGemma 预训练见过哪些记录。

## 2. 文件在哪里

| 位置 | 内容 |
|---|---|
| GitHub 仓库 `A_data/` | 代码 `scripts/`、`README.md`、`CONTRACT.md`、本文档、`figures/`、`logs/`、`results/*.csv` |
| Google Drive `A_data_for_drive_<日期>.zip` | 数据表、特征表、预训练清单、实验 1 逐行预测。解压到 `A_data/` 下面，目录结构和 README 一致 |
| 不传 | `raw/` 原始数据（9 GB）。要从头重建，用 README 里 "Rebuild" 一节的命令下载 |

## 3. 实验 2 数据：B 和 C 主要用这部分

所有表都靠两个 ID 互相连接：**`MODEL_ID`**（DepMap 细胞系 ID，例如 `ACH-000001`）和 **`DRUG_KEY`**（跨研究统一的药物 ID，例如 `IK_AFJRDFWMXUECEW`）。在建模用的数据表里，它们叫 `cell_id` 和 `drug_id`。

**建模直接用这两张表**（`processed/exp2_table/`）：

| 文件 | 记录数 | 说明 |
|---|---|---|
| `exp2_aac.csv.gz` | 1,106,232 | endpoint `aac`，unit `fraction_0_1`，每对都有 |
| `exp2_ln_ic50.csv.gz` | 840,302 | endpoint `ln_ic50`，unit `ln(uM)`，只含有限的 IC50；`ic50_in_range` 标出外推值。注意分母不同：这张表里 GDSC2 有 53% 落在范围内，占的是"有 IC50 的对"；下面规模表里的 28.4% 占的是"全部对" |

必备列：`record_id`（`研究:细胞:药`）、`dataset`、`cell_id`、`drug_id`、`endpoint`、`unit`、`value`。可选列：`smiles`、`cell_description`、`cancer_type`、`drug_name`、`n_rep`、`ic50_in_range`。表里不放基因和指纹特征，树模型按 ID 连接下面两张特征表。

下面是原始的分研究表和特征表：

| 文件 | 每行是 | 主要列 |
|---|---|---|
| `processed/exp2_response/<STUDY>.parquet` | 一个细胞-药物对 | `AAC`（0-1，越大越敏感）、`LN_IC50_UM`、`IC50_IN_RANGE`、`N_REP` |
| `processed/exp2_features/cells.parquet` | 一个细胞系（969 个） | `cell_line_name`、`lineage`、`primary_disease`、**`DESCRIPTION`**（一句英文描述，可直接放进 TxGemma 的 prompt） |
| `processed/exp2_features/drugs.parquet` | 一个药（58,328 个） | `NAME`、**`SMILES`**（RDKit 规范化，可直接放进 prompt）、`INCHIKEY`、`STUDIES` |
| `processed/exp2_features/cell_lincs978_log2cpm.parquet` | 一个细胞系（1,478 × 978 基因） | log2(CPM+1)，给树模型和 MOLI 这类模型用 |
| `processed/exp2_features/drug_morgan1024.parquet` | 一个药（58,328 × 1,024） | Morgan 指纹，半径 2 |
| `processed/pretraining/tdc_gdsc_inventory.csv` | 一个药-细胞对（191,206 个） | `drug_id`、`cell_id`：TDC GDSC1 + GDSC2 里出现过的组合，见第 5 节 |

各研究规模：

| 研究 | 细胞-药物对 | 细胞系 | 药 | IC50 落在测试剂量范围内的比例（分母：全部对） |
|---|---|---|---|---|
| GDSC2 | 84,464 | 615 | 163 | **28.4%** |
| CTRPv2 | 357,125 | 821 | 543 | 85.2% |
| PRISM | 642,321 | 476 | 1,432 | 59.6% |
| gCSI | 11,839 | 527 | 42 | 50.4% |
| CCLE | 10,483 | 473 | 23 | 33.2% |
| NCI60 | 2,408,549 | 69 | 57,174 | 50.2% |

读取示例：

```python
import pandas as pd
r = pd.read_parquet("processed/exp2_response/GDSC2.parquet")
cells = pd.read_parquet("processed/exp2_features/cells.parquet")          # index = MODEL_ID
drugs = pd.read_parquet("processed/exp2_features/drugs.parquet")          # index = DRUG_KEY
df = r.join(cells[["DESCRIPTION"]], on="MODEL_ID").join(drugs[["NAME", "SMILES"]], on="DRUG_KEY")
```

## 4. 给 B（TxGemma LoRA）

1. **预测目标建议用 AAC，不用 ln(IC50)，但要全组确认**（refined vision 原计划是 ln(IC50)）。两张表都备好了，定哪个都不耽误。 GDSC2 只有 28% 的对，IC50 落在实际测过的剂量范围内；25% 的对 IC50 超出测试范围，是拟合曲线外推出来的（中位数约 24 µM）；46% 的对根本没有 IC50（细胞没死到一半，曲线降不到 50%）。如果仍想用 ln(IC50)，请只用 `IC50_IN_RANGE == True` 的对，并在报告里同时给出 AAC 的结果，因为只用这部分数据会偏向药有效的情况（AAC 中位数 0.24，全部数据是 0.08）。
2. **Prompt 素材已经准备好**：细胞用 `cells.DESCRIPTION`，药用 `drugs.SMILES`（必要时加上 `NAME`）。
3. **划分以 C 冻结的名单为准**，A 不另外发布划分。C 的名单出来后，A 的 LightGBM 会按同一份名单预测全部目标记录，B 的结果直接和它比。
4. **解析失败的输出请保留并标记**，不要丢弃，也不要填一个固定值。报告每次运行的失败率。最终怎么处理（同步剔除 / 重试 / 评估时允许缺失）需要全组定，见 `CONTRACT.md` 第 5 节。
5. **两个输入细节**：细胞名用 `MODEL_ID`（有 1 个 `cell_line_name` 含逗号，任何按逗号切分的文件格式都会出错；约 40% 的细胞描述句子里也有逗号）；5 个主研究里有 8 个药的 SMILES 超过 400 字符（最长 561），prompt 可能超过长度上限，被截断或报错。
6. **预训练重叠**：A 已经把 TDC 的 GDSC1 + GDSC2 药敏数据整理成项目 ID 的清单（第 5 节）。请 B 核实 TxGemma 的训练说明里是否还用过其他药敏任务，有的话告诉 A 一起加进清单。报告里要写清楚"未见"指的是"本项目训练集里没有"，不一定是"预训练没见过"。
7. **4080 电脑适合跑 TxGemma**。A 的树模型只用 CPU，用不到它。

## 5. 给 C（划分与评估）

- **数据表**：`processed/exp2_table/exp2_aac.csv.gz` 和 `exp2_ln_ic50.csv.gz`，一个目标一张表，全部 ID 是字符串，`record_id` 唯一且重建后不变。GDSC2 作源研究，CTRPv2、PRISM、gCSI、CCLE 作目标。需要 NCI60 的话我再单独导一张（240 万条）。
- **四个分组的规模**（GDSC2 作源，`logs/exp2_exposure_groups.csv`）：

| 目标 | 见过药 + 见过细胞 | 见过药 + 新细胞 | 新药 + 见过细胞 | 新药 + 新细胞 |
|---|---|---|---|---|
| CTRPv2（357,125） | 8.1% | 5.2% | 52.7% | 34.0% |
| PRISM（642,321） | 4.7% | 2.6% | 60.0% | 32.7% |
| gCSI（11,839） | 47.2% | 16.6% | 26.8% | 9.5% |
| CCLE（10,483） | 35.4% | 15.5% | 34.3% | 14.7% |

  同一对细胞和药可能在源研究和目标研究里各测过一次（例如 GDSC2 和 CCLE 共有 3,557 对，见 `logs/exp2_overlap.csv`）。它们落在"见过药 + 见过细胞"组，是跨研究的重复测量，不是泄漏；评估时会看到训练集和测试集有共同的药-细胞对，原因就在这里。这个数会比 3,557 小：3,557 是两个研究的全部共有对，而正式名单会先留出一部分 GDSC2 细胞系，训练集里的共有对就少了（用 C 的默认设置试跑时，C 的 audit.json 报的是 2,785）。

  新药的记录在大研究里占绝大多数（PRISM 93%、CTRPv2 87%），所以"对新药能不能泛化"可以测得很充分。小分组要带 n 报告（例如 CCLE"见过药 + 新细胞"只有 1,629 条），建议记录数少于约 1,000 的分组只报描述统计。这张表是按源研究的全部细胞和药算的；正式名单留出一部分源研究细胞和药之后，各组比例会稍有变化。
- **预训练清单**：`processed/pretraining/tdc_gdsc_inventory.csv`，两列 `drug_id`、`cell_id`。来源是 TDC 药敏任务的 GDSC1 和 GDSC2 文件（Harvard Dataverse 文件号 4165726、4165727），TxGemma 就是在 TDC 任务上训练的。
  - TxGemma 没公布具体用了哪些记录，所以这里列的是 TDC 文件里的**全部**组合，是一个上限：匹配上的记录"可能见过"，没匹配上的是"未知"，不能说成"没见过"。
  - 映射：药先按结构（InChIKey 前 14 位）对，再按药名对；细胞系先用项目自己的映射，再按名字对 DepMap。GDSC1 的 208 个药里有 164 个匹配上，GDSC2 的 137 个药里有 134 个；细胞系分别是 952 / 958 和 802 / 805。没匹配上的名单在 `logs/pretraining_unmatched.csv`，大多是没有公开结构的代号药，另有抗体 Cetuximab。
  - 各研究里能在清单中找到的对：GDSC2 77%、gCSI 55%、CCLE 42%、CTRPv2 13%、PRISM 7%。
- **可选的按药指标**：综述要求按药报告（每个药内部的 Spearman 取平均，以及 Spearman > 0.5 的药占比），并和"只按药取平均"的基线并排放。`scripts/evaluate.py` 里有现成实现（用综述的 ai4clinic 包），可以拿去用。

**实验 1 的逐行预测**（`results/exp1_preds/`）只能用于实验 1 自己的矩阵，**不能直接做见过/没见过分析**：实验 1 的 ID 带研究前缀（`CTRP.xxx`、`GDSC.xxx`），不同研究之间原样交集为 0，照做会把所有跨研究的对都标成"新药 + 新细胞系"而且不报错。见过/没见过的分析请用实验 2。

## 6. 实验 1 结果（答辩可以直接用）

R²，粗体是我们的结果，括号里是论文的。图见 `figures/fig1_r2_vs_xia.png`。

| LightGBM 训练 \ 测试 | CTRP | GDSC | CCLE | gCSI |
|---|---|---|---|---|
| CTRP | **.65** (.67) | **.22** (.25) | **.55** (.56) | **.49** (.54) |
| GDSC | **.20** (.19) | **.56** (.55) | **.43** (.41) | **.47** (.58) |
| CCLE | **−.10** (−.01) | **−.20** (−.03) | **.70** (.60) | **.31** (.26) |
| gCSI | **−.21** (−.02) | **−.23** (−.03) | **.17** (.22) | **.74** (.50) |

主要结论：

- **复现成功**：大研究（CTRP、GDSC）训练出来的模型能推广到其他研究，和论文一致。
- **小研究推不出去**：CCLE 只有 24 个药，gCSI 只有 16 个，用它们训练的模型测到别的研究上，R² 都是负的，和论文的结论相同。
- **RF 比论文的 RF 好**：跨研究的格子平均高 0.16。已经验证是参数造成的：我们每次分裂只看 1/3 的特征，论文用的是全部特征。在 gCSI → CCLE 这一格，改用全部特征后 R² 从 0.15 降到 −0.15（论文是 −0.09）。
- **结果稳定**：换 3 个随机种子，R² 的标准差 ≤ 0.05；训练行数翻倍，R² 最多只多 0.03。所以只用部分数据训练不影响结论（`figures/fig2_sample_size.png`）。

## 7. 实验 2 初步结果：LightGBM 与朴素基线（A 的内部自查划分，目标 AAC）

**这是 A 用自己的划分做的预演，不是正式结果。** 逐行指标在 `results/exp2_metrics.csv` 和 `results/exp2_baselines.csv`。 划分方式按 proposal 和 refined vision 的设计（GDSC2 留出 20% 细胞系和 20% 药，按细胞系抽 5% 适配集，cell-blind 验证集早停），用来提前看清楚问题出在哪。C 的正式名单出来后，A 会在那份名单上重跑。

LightGBM 用 978 个基因 + Morgan 指纹，在 GDSC2 的训练部分上训练。`drug_mean` = 训练集里这个药的平均 AAC（新药就用总平均）。

| 研究 · 分组 | LightGBM 全局 Spearman | drug_mean 全局 Spearman | LightGBM 按药 Spearman | 按药 Spearman > 0.5 的药占比 |
|---|---|---|---|---|
| GDSC2 · test_cell（新细胞） | 0.71 | 0.66 | 0.27 | 20% |
| GDSC2 · test_drug（新药） | 0.24 | — | 0.33 | 21% |
| GDSC2 · test_both | 0.11 | — | 0.17 | 10% |
| CTRPv2 · 见过的药 | 0.54–0.57 | 0.46–0.47 | 0.33–0.37 | 24–26% |
| CTRPv2 · 新药 | 0.17–0.20 | — | 0.16–0.21 | 4% |
| PRISM · 见过的药 | 0.57–0.58 | 0.54 | 0.16–0.27 | 4–9% |
| PRISM · 新药 | 0.09 | — | 0.05–0.08 | ≤ 1% |

主要结论：

- **全局指标主要靠"药本身的强弱"撑起来**：GDSC2 新细胞上 LightGBM 的全局 Spearman 是 0.71，只按药平均就有 0.66；按药算只剩 0.27。这和综述的提醒一致，所以按药指标必须报。
- **新药是主要难点**：CTRPv2 和 PRISM 的新药上，全局 Spearman 只有 0.09–0.20；gCSI、CCLE 的新药上接近 0（0.01–0.07）。
- **跨研究的上限不高**：同一对细胞和药在两个研究里测的 AAC，按药的一致性中位数只有 0.22–0.50（`figures/fig4_consistency.png`，`results/exp2_consistency.csv`，含 NCI60）。模型在跨研究上的按药 Spearman（0.05–0.44）要和这个上限放在一起看。
- **5% 线性校正提不高 Spearman**：校正是对所有预测做 y = a·预测 + b，不改变排序，所以全局和按药的 Spearman 在数学上都不变，只有 MAE、R² 会变。A 在自查划分上试过：改成"按药加偏移"后，全局 Spearman 从 0.12–0.23 升到 0.65–0.79（全局指标里"药的强弱"那部分被补上了），但**按药 Spearman 一点没变**，因为同一个药内部的排序还是没动。要改善按药排序，只能靠模型本身学到细胞差异（比如 LoRA 继续微调）。这需要全组决定适配实验报告哪些指标，见 `CONTRACT.md` 第 5 节。
- R² 在跨研究上大多接近 0 或为负：不同研究的 AAC 整体高低不一样（批次效应），R² 会惩罚这种平移，Spearman 不会。所以跨研究建议以 Spearman 为主。

## 8. 已知的问题和局限

| 问题 | 影响 | 为什么这样处理 |
|---|---|---|
| CTRP 只用了 20 万行（全部 508 万行） | 数据翻倍后 R² 最多只多 0.03 | 全部数据要 40 GB 内存，电脑只有 16 GB |
| 小研究训练的模型，跨研究 R² 比论文低 0.1–0.2 | 正负号和结论都和论文一致 | 原因没查清，可能是树的数量设置不同（论文没写具体系数） |
| 同研究自测，gCSI 的 R² 比论文高（0.74 vs 0.50） | 不影响跨研究结论 | 和参数无关（4 种设置都是 0.77），可能是数据版本不同 |
| 论文的数值是从表格图片里读出来的 | 读错的话，对比会有偏差 | 原文的表格是图片格式，**请有人对照原文再核一遍** |
| 实验 2 的特征和实验 1 不同（DepMap 表达 + Morgan 指纹） | 两个实验的分数不能直接比 | 作者的特征只覆盖他那 4 个研究，Dragon 是付费软件 |
| PRISM、CCLE 的剂量范围是按原论文的实验设计填的 | 只影响 `IC50_IN_RANGE` 这一列 | 这两个 PSet 里没有每次实验的剂量 |
| GDSC2 有 27 个药没有分子结构，已删除；808 个细胞系里只有 615 个有表达数据 | GDSC2 规模变小 | 模型需要分子结构和表达才能做输入 |
| 药物合并靠 InChIKey 前 14 位和名字自动完成 | 立体异构体和盐型会被合并成一个药，每个药只保留一个 SMILES（例如多柔比星和表柔比星、克唑替尼和 (S)-克唑替尼）。5 个主研究的 1,827 个药里有 280 个合并了不止一种结构，见 `drugs.N_DISTINCT_SMILES` | 跨研究匹配要求宽松；已排除 17 个会把不同化合物合到一起的库标签名（例如 "ROCHE KINASE SET"） |
| 预测目标从 ln(IC50) 改为 AAC | 不能和综述的 GDSC1 ln(IC50) 结果逐格比较，只能定性比较 | IC50 大量缺失或外推，且缺失和药效相关；综述本身推荐面积指标（`CONTRACT.md` 第 1 节） |
| ln(IC50) 表里有少量离谱值：IC50 大于 1 mol/L 的有 1,821 条（GDSC2 1,199、PRISM 561），是曲线拟合外推出来的 | 用 ln(IC50) 时会拉大误差 | 保留原值不改，用 `ic50_in_range` 过滤即可；用 AAC 不受影响 |
| CTRPv2 里 AAC 和 ln(IC50) 在同一个药内部只弱相关（按药 Spearman 中位数 −0.40，其他研究 −0.51 到 −0.97） | 用 AAC 不受影响；用 ln(IC50) 时 CTRPv2 结果要谨慎 | 原因没查清，写进局限 |
| 没有做按癌种留出（cancer-type-blind）的划分 | 综述列了 5 种划分；我们实际覆盖哪几种，以 C 的正式名单为准 | 要多训练一套 TxGemma，时间不够 |
| AAC 用的是各研究自己剂量范围上的重算值，没有统一到同一个浓度区间 | 跨研究的 AAC 绝对值不完全可比（一致性热图里 GDSC2–PRISM 是 0.51，综述 Fig. 5 是 0.376；GDSC2–CTRPv2 是 0.57，和综述正文的约 0.6 接近） | 统一区间要重新拟合所有曲线，作为 future work |
| 没有训练 UnoMT（proposal 写的是"若时间允许"） | 实验 1 只有 RF 和 LightGBM 两个模型 | 时间和算力优先给了 TxGemma 微调，也就是教授反馈的重点 |
| `audit_metrics.py` 需要 `processed/pset_csv/`（902 MB），不在 Drive 包里 | 只有这一项要先本地重建才能复现 | 太大；用 README 的重建命令生成 |

## 9. 接下来谁做什么

| 事项 | 负责人 | 前提 |
|---|---|---|
| 确认预测目标改为 AAC | 全组 | — |
| 冻结正式名单（源研究划分 + 5% 适配细胞系） | C | 数据表（已备好） |
| 在正式名单上跑 LightGBM 对照 | A | C 的名单；A 已用自己的划分预演过，约 5 分钟 |
| 确认 TxGemma 解析失败怎么处理、5% 适配细胞系只用一份代码选 | 全组 | — |
| TxGemma LoRA 微调（可加一组 DoRA），以及 5% 校准实验 | B | C 确认划分 |
| 见过/没见过分组评估、预训练重叠核查，所有模型用同一套指标 | C | A、B 的预测结果，A 的预训练清单（已备好） |
| 给 A 的账号发 GitHub 仓库推送邀请 | B | — |
| 决定谁整合 PPT | 全组 | — |

有问题直接找 A。数据或代码出错的话，请说明文件名和行号。

