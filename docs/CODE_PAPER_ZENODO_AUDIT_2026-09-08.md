**代码—论文一致性与 Zenodo 发布审查（2026-09-08）**

结论：项目的核心协议结论和主要经济图表与当前论文匹配，已经具备科研复现材料的基础。但目前不宜直接将默认入口描述为“完整复现论文的发布版”：M1 实验存在需要重算的观测口径问题，复现入口会把失败或大量跳过包装成成功，部分代码说明和发布文档落后于正文。无需因此推翻 257/256 阈值及支付解耦结论；应先修正这些具体问题，再冻结用于论文引用的版本。

审查基于 artifact 提交 `6f10e224d211bd41669dacee47398fbbb9979b60`、独立 manuscript 仓库提交 `8fbd644`。二者在审查开始及写报告前均无未提交修改。运行使用 `git archive HEAD` 导出的独立副本，包含 89 个跟踪文件；没有覆盖原仓库保存的实验结果。本次仅新增本报告及配套证据摘要，未修改生产代码、正文或元数据，也未上传 Zenodo。

机器可读结果见 [CODE_PAPER_ZENODO_AUDIT_2026-09-08.evidence.json](CODE_PAPER_ZENODO_AUDIT_2026-09-08.evidence.json)。本次沿用已有 Python 环境，没有从零安装依赖，因此“本机独立发布副本复现成功”和“README 可在新机器直接安装成功”是两个不同结论。

下表区分实际复现结果与这些结果能够支持的论文论断。

| 论文论断或材料 | 代码及本次验证 | 判断与证据范围 |
|---|---|---|
| 257 个 not-present 签名改变 build rule；256 个沉默席位阻断 affirmative quorum | `difftest/` 对固定规范运行；两个关键 predicate 测试类共 160 项通过，覆盖 0–512 计数及 proposer-boost 组合 | 匹配。256 沉默路线还需要下一 proposer 的条件，不能只报席位数而省略该条件 |
| PTC 判定与支付 quorum 解耦 | `exp92` 的 12 个交叉格全部复现：255/256 时 FULL，257/258 时 EMPTY；59% 到期，60%/61% 结算；结算 debit 为 100,000,000 gwei | 与补充表 S1 一致。这是主网委员会规模的可执行谓词实验 |
| 缩小规模的 orphan-and-still-pay sanity check | `exp81 --seeds 8 --slots 64`：诚实组 0/66、全 PTC 攻击组 66/66 孤立，另有 1 个右删失样本；两组 debit 同为约 259.0M gwei | 匹配。属于缩小规模模拟，不是完整主网部署或真实招募实验 |
| 293 项规范一致性测试，其中 206 项执行生成的规范 | 从 `5366cb59eb39e4ec1d6c468a79cceb626c14c048` 生成 pyspec，显式设置 `EPBS_PYSPEC_DIR` 后，293 passed、0 skipped，4.41 秒 | 匹配。未提供规范时默认入口只得到 87 passed、206 skipped |
| 四个 mutation 均可被真正的 differential tests 单独发现 | 在隔离副本仅运行上述 160 项规范对照；四个 mutant 分别产生 9、9、11、2 个断言失败，均无 error/skip | 匹配。这里独立验证了正文的较强陈述；当前 `exp101` 默认入口本身没有保证“规范测试单独杀死 mutant” |
| 935,314 块 delivered-payload 校准面板 | 面板随 Git 归档分发；覆盖 2026-02-21 至 2026-07-10，共 140 天；区块高度、哈希、slot 均唯一；六列均无空值，无负值 | 匹配。median 0.0102956173、mean 0.0283510014、p99.9 1.3657276240、max 568.4284902187 ETH |
| 主要图表及保存结果 | 重跑 `exp81/86/92/95/98/101/102`，7 份 JSON 与仓库结果结构和值完全一致；三幅主要图的 RGB 像素及规范化 PDF 文本一致 | 匹配。图片文件字节摘要不同，不能宣称文件逐字节相同 |
| Operator concentration | `exp95` 重现 51 个已归属 operator、37.22% stake、最大 7.45% | 数字匹配。输入是代码内保存的份额表；仍应补原始快照、准确来源链接和字段定义 |
| Boost 窗口后的 persistence | `exp102` 重现 50% 权重相等、51% 时 EMPTY 权重更高，以及反向投票的 rescue control | 支持共享视图、外部放入投票后的条件性权重结论；没有真实网络传播实验，也没有独立的 withholding persistence arm |
| M1 防御的收益与实现 | `exp86` 的保存数字可逐值复现，但 +1.6M 来自两个尚无后继块的观测；支付协议本身没有切换到 M1 | 需要修正统计口径，并明确为会计反事实。不能把该数字当作已观察到的防御后收益 |

以下按修正优先级列出问题。“必须”指本次审查建议的论文证据与可靠复现标准，不是 Zenodo 平台对文件名或项目结构的强制规定。

1. **优先修正 M1 的观测口径，再更新正文和表 S3。**

   [exp86_mitigation_eval.py](../experiments/exp86_mitigation_eval.py) 第 90–104 行使用 `child is not None and ... EMPTY` 判断孤立，随后在 `else` 中记入执行收益。因此，没有后继块的 reveal 也被当成成功收益。相比之下，[exp81_ptc_orphan_probe.py](../experiments/exp81_ptc_orphan_probe.py) 第 95–103 行已将同类样本单独记为 right-censored。

   本次在隔离副本中仅增加观测计数，保留原有模拟及收益计算，重跑 M1 攻击组的 16 个种子（4000–4015）：135 个 reveal 中，133 个观察到 EMPTY 后继，2 个没有观察到后继。后两者贡献的平均执行收益为 **1,558,667.285371674 gwei**；原有 M1 平均 utility 为 **1,558,667.285371676 gwei**，两者仅差浮点舍入。也就是说，正文的 **+1.6M** 完全由这两个未完成观测的样本贡献。已观察样本的孤立率为 133/133，而非把未观察样本纳入后的约 0.99。

   应统一收益、支付结算和 payload 状态的观察窗口：可以增加不计入新实验样本的后续观察槽，或明确只对可评估样本估计并单独报告删失。需要同步检查未决 debit/refund，不能只机械地将 +1.6 改成 0。完成后重算诚实组、攻击组及 M1 组，更新 `exp86_mitigation_eval_s16.json`、`manuscript/main.tex` 第 1425–1428 行和 `manuscript/supplementary.tex` 第 184–194 行。核心阈值和支付解耦实验不依赖这个收益口径。

2. **让完整复现入口如实报告失败和缺失规范。**

   [reproduce_paper3.sh](../experiments/reproduce_paper3.sh) 第 16 行只有 `set -u`。本次将 `PY` 指向 `/usr/bin/false`，使所有 Python 调用失败，脚本仍打印 `DONE` 并以 **0** 退出。默认环境缺少规范时，206 项规范对照全部 skip，入口也照常成功。旧 JSON 已随包存在，因此只检查输出文件“存在”还会误把上一次结果当成本次成功结果。

   建议加入失败即停或可靠的失败汇总，例如 `set -euo pipefail`；使用当前环境中的解释器（如 `PY="${PY:-python}"`）并通过 `"$PY"` 调用；完整论文复现模式必须验证规范提交、生成模块路径、执行数和 skip 数。可以保留不带规范的快速检查模式，但应单独命名并明确不能用它声称“293 项规范审查全部通过”。建议将本次输出写入独立 run 目录，并生成运行清单，避免与历史结果混淆。

3. **提供能在新机器安装的完整环境，并明确规范生成环境。**

   [README.md](../README.md) 第 21–23 行创建 `epbs` 环境，但脚本默认调用作者机器 `pbs-gym` 的绝对路径。Quick start 的安装命令漏了 `matplotlib` 和 `gymnasium`：前者被 `exp97/98/99` 直接导入，后者经 `exp81/86 → exp27 → exp14_common → epbs.rl.coalition_env` 导入。规范的运行依赖也未在 quick start 中安装。

   增加经过验证的 `environment.yml` 或 requirements/lock 文件，并统一 README、artifact map 和 shell 入口。需要分别说明分析依赖、规范生成依赖、规范运行依赖，或合并为一个经实测的环境。上游固定提交的 `pyproject.toml` 要求 Python >=3.11；本次是用已有 `pyspec` 的 Python 3.12.13 生成规范，再由 `pbs-gym` 的 Python 3.10.19 导入运行，不能据此推断 upstream 的整套安装过程支持 Python 3.10。

   当前用户旁边的原始 `consensus-specs` checkout 为 `015d72704`，与论文固定版本不同。本次没有切换它，而是在独立 clone 检出固定提交并重新生成规范。因此最初环境未通过完整对照，不是核心 port 算法不匹配；release 必须让普通读者也能明确选择正确版本。

4. **把防御及 persistence 的文档改到代码实际支持的证据层级。**

   `exp86` 第 84–104 行先按现有协议算 debit，再把孤立样本的 bid 加回 utility；没有实现 delivery certificate 验证器、真正的 payment-void 状态转换或防止 withholding 逃款的机制。正文已经承认交付证明、有效性、可用性和防滥用问题，但脚本第 8–19 行仍使用旧的“按 canonicality 退款”“与 canonical outcome 不一致就惩罚”“扩大/加权 PTC 就随总 stake 缩放”等说法，与正文 M2/M3 的限定直接冲突。

   推荐保留会计反事实分析，在脚本、输出 schema、README 和表 S3 中明确称为“及时交付攻击轨迹上的事后退款反事实”，同步修正 M2/M3 文案。M2 的默认 `p_seat=0.0014` 也不同于正文计算协议下界所用的 `p_seat=0`：脚本输出的 0.6168/8.58/82.60 ETH 与正文的 0.257/8.23/82.24 不是同一个情景。应增加清晰的零基线命令或结果行，避免读者把这一差异当成算错。另外，正文同质假设下 `257 × 32 × 0.001 = 8.224` ETH，通常保留两位小数应为 8.22；8.23 这一处应一并检查舍入口径。

   [exp102_orphan_persistence.py](../experiments/exp102_orphan_persistence.py) 第 26–27 行声称查询 `get_head`，实际第 91–100 行直接写 `latest_messages`，第 149–161 行仅比较 `get_weight(FULL)` 和 `get_weight(EMPTY)`，随后六个槽没有新的竞争块或投票。实验的 50% 结果是权重相等，不是实际 fork-choice 最终返回一个 `TIE` 节点。论文第 745 行之后已说明共享视图、直接放入投票和异步传播未解决，应保留这些限制，并将前面的“测试 head/branch survives”表述与执行内容统一。

   两种合理方案是：准确称为“boost 过期后的条件性权重检查”，或增加真正的 `get_head`、所选 head 的受害块 ancestor status、正常 attestation 消息路径和后续竞争分支检查。`exp102` 当前只有 signing 路线；若要声称两条路线都做过 persistence 模拟，需要再加入 256 个沉默席位加受控 proposer 的场景。发布当前条件性研究材料本身不要求先完成真实网络或防御协议工程实现。

5. **重写 claim → command 主映射，避免旧实验混入当前论文证据。**

   [docs/PAPER3_ARTIFACT_README.md](PAPER3_ARTIFACT_README.md) 被 README 和 `.zenodo.json` 称作权威映射，却仍将 `exp82/83/87/93` 放在主要论断下面，保留 4,800 块旧校准、合成 operator 数量及旧主产物列表，缺少对 `exp95/101/102` 的完整最新映射。根 README 已正确说明上述旧实验仅保留作来源记录，两份文件目前互相矛盾。

   按当前 `main.tex` 和 `supplementary.tex` 重新列出每一项正文/补充材料、命令、固定参数、期望数字、输出文件和限制；将旧实验统一放入历史记录清单。`tab:boundary`、`tab:participation`、`tab:mit` 已在补充材料，应标为 S1/S2/S3 并附 label。原样保留已停用且因旧面板不分发而无法运行的脚本并非平台问题，但不能继续把它们描述为当前论文主实验。

   [config.py](../config.py) 第 44–72 行还保留已经停用的 Tier 1 `SimConfig/DEFAULT`，其中“withheld payload 一定达不到 payment quorum”的注释会误导读者。检索未发现主实验使用该配置，属于应移除或明确标记的历史说明，不是当前执行路径支付逻辑反了。`exp97` 的 docstring 也应删除旧 median/mean/p99.9 描述。

6. **补齐数据来源证据，并防止重建脚本将缺失数据当成功。**

   `.zenodo.json` 的 description 已正确写 delivered payload，但最后 `notes` 仍称主数据来自 `builder_blocks_received`。应统一为八个 relay 的 `proposer_payload_delivered` 主源，RelayScan 的 parent-hash/bid 信息及 XBlock 的链上字段作为交叉核验。

   目前 bundled parquet 足以离线重画三幅图，但无法单独重新证明 172,088 块 hash 对照、145,509 块 coinbase 对照和重组高度裁决。这些步骤需要仓库外的 RelayScan/XBlock 原始文件。本次没有重新网络抓取八个 relay 的全部数据，也没有重新执行这两项原始来源交叉核验；本报告没有把 README 已有的核验率当成本次独立测得的核验率。

   建议增加数据说明文件，记录六列定义、单位、UTC 窗口、来源网址、获取时间、版本/分片清单、SHA-256、重组裁决与缺失处理，并保存结构化 `data_quality_report.json`。对 Rated 的 51 行份额表，应同时保留可分发的原始快照或获取证据。当前面板 SHA-256 为 `bf68b5d9a5e73aec3116d7a4bb8541707d016e26cd6bb62ac83fe270f628cbc1`，大小 75,086,896 字节。

   [exp103_fetch_delivered_payloads.py](../experiments/exp103_fetch_delivered_payloads.py) 第 77–86 行重试失败后返回 `[]`；`walk` 第 108–109 行将它作为空窗口向前跳，最后仍可写“complete”cursor。顶层也只打印某个 relay 的失败，不使整个任务失败。应区分请求失败与合法空页，保留失败游标并返回非零状态，记录每个 relay 的完成度。这是代码中确认存在的重建可靠性风险，不能据此断言当前已缓存面板一定缺失过数据。

   `exp104` 会打印重复记录的 hash/value 差异，但不是 docstring 所称的全部“asserted”；同 hash 的 value 冲突仍可能按 relay 排序取第一条。应明确冲突策略和允许的核验容差，把完整性、冲突数及核验覆盖率写入可审查结果，而不是只打印成功统计。

7. **补 release 溯源及适用于公开包的验证入口。**

   [exp92_exact_ptc_payment_boundary.py](../experiments/exp92_exact_ptc_payment_boundary.py) 第 100 行将 `artifact_commit` 硬编码为 `7939874`，所以重新运行也会报告旧提交。应从构建时 release manifest 读取版本/提交，并兼容没有 `.git` 的 Zenodo 下载包；仅在运行时执行 `git rev-parse` 不足以覆盖归档包。

   建议统一保存 artifact 版本和 commit、规范完整 commit、Python/依赖版本、参数、种子、输入校验值、输出文件及 passed/failed/skipped 数。`exp101` 当前会把任意非零测试退出都计为 killed，而且 baseline 不通过时只是 `return`；应区分断言失败与导入/环境错误，并让无效 baseline、未应用 mutant 或未达目标的结果返回失败。固定规范路径应使用绝对路径，否则 mutation 的临时副本可能失去原先通过相邻目录找到的规范。

   [tools/check_consistency.py](../tools/check_consistency.py) 在本地完整工作区通过，但在 Git 发布副本中实际因找不到 `manuscript/main.tex` 而抛出 `FileNotFoundError`。论文被独立管理且不分发是合理选择；建议为检查器提供无需私有论文的 release 模式，将数据、结果及入口检查与作者本地的论文图文检查分开。无 Git/无 manuscript 的归档下载包应作为一次明确的发布验收环境。

8. **完善 Zenodo 元数据和引用流程，保留已有正确部分。**

   当前四位 creators、作者顺序、机构、已有 ORCID 和 MIT `LICENSE` 均已填写，与当前论文对应；不是待补的空模板。`.zenodo.json` 的 `upload_type=software`、开放访问和 MIT 字段已有。需要修正的是旧数据来源 notes、过强的“一次命令全部复现”描述，并在冻结版本后明确 version/tag 与对应 commit。

   `manuscript/main.tex` 第 1589 行仍写 `https://doi.org/<DOI>`，且文字称归档已经 deposited。应在实际发布后填写准确 DOI；若目前只是预留 DOI，应准确描述状态。代码归档应使用自己的 DOI，不能将论文 DOI 填成代码记录 DOI。论文以后获得 DOI 时，再作为 related identifier 关联；不需要现在编造。

   `CITATION.cff`、环境锁定、CI、校验清单、CHANGELOG 和数据说明都是值得补的科研发布材料，但不是 Zenodo 要求每个软件项目必须具有的文件。已有 `.zenodo.json` 时，Zenodo 的 GitHub 集成会优先使用它，忽略 `CITATION.cff` 中的元数据；增加 CFF 后需确保两者同步。推荐论文引用用于生成该组结果的具体版本记录，使后续代码更新不会改变所引用的证据。

   MIT 是作者代码的许可；应另外说明原始数据和第三方材料的来源及适用许可，不能仅凭顶层 MIT 推断所有来源数据均可重新授权。固定 `consensus-specs` 的项目许可为 CC0-1.0，可在第三方来源说明中清楚归属。本次未核定所有 relay/XBlock/Rated 材料的再分发条款，不对其虚构统一许可。

建议的最小发布验收顺序是：修正 M1 观测及结算口径并同步论文数字；修正完整复现入口和依赖环境；更新实验映射、数据说明与元数据；在不含 `.git` 和 `manuscript` 的新导出副本中完成主实验、293 项无跳过规范测试和 mutation 检查；最后冻结版本并发布归档。更完整的网络模拟、交付证明协议实现和 RL 扩展可以作为后续研究，当前论文不应将其写成已经验证的结果。

打包时优先从经过检查的提交/tag 导出。当前 `.gitignore` 已排除 manuscript、IDE 文件、缓存和原始 relay shards，跟踪的 75 MB 面板确实进入 `git archive`。直接压缩 Finder 中整个工作目录会包含被 Git 忽略的内容。对本次跟踪文本的常见 credential 模式扫描未发现凭证命中，但在两个历史 JSON 中发现本机绝对路径，发布清理时应移除或改为相对路径。该扫描范围不包含 Git 历史，也不是对所有可能秘密格式的证明。

Zenodo 官方说明于 2026-09-08 只读核对：

- [Describe software](https://help.zenodo.org/docs/github/describe-software/)：`.zenodo.json` 与 `CITATION.cff` 的支持和优先级。
- [Zenodo JSON file](https://help.zenodo.org/docs/github/describe-software/zenodo-json/)：GitHub release 归档的元数据格式。
- [Reserve a DOI](https://help.zenodo.org/docs/deposit/describe-records/reserve-doi/)：预留 DOI、正式发布时注册 DOI，以及代码记录与论文记录的 DOI 区别。
- [Manage versions](https://help.zenodo.org/docs/deposit/manage-versions/)：不同文件版本拥有独立记录和持久标识，并与其他版本关联。
