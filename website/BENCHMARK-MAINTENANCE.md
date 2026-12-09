# HUMANO Benchmark — Leaderboard 维护指南

本说明面向 HUMANO 网页开发者和评测结果维护人员。Leaderboard 是静态页面：新增模型、更新成绩、发布评测协议和发布 Recent Updates 通常只需要编辑 `benchmark-data.js`，不需要手动修改 HTML 表格、排名或雷达图。

## 1. 本地预览与文件职责

解压后在当前目录运行（也可以直接打开 `benchmark.html`）：

```bash
python3 -m http.server 4173
```

浏览器访问 `http://localhost:4173/benchmark.html`。无需 npm 安装或构建；项目内的静态资源可以离线加载，外部论文和网站链接需要联网。

| 文件 | 用途 | 日常更新是否需要修改 |
| --- | --- | --- |
| `benchmark-data.js` | 评测成绩、提交信息、更新记录、图标映射 | 是 |
| `benchmark-app.js` | 表格渲染、排名、搜索、雷达图、更新记录跳转 | 否 |
| `benchmark.css` | 排行榜局部样式、主题色、排名色、移动端布局 | 否 |
| `benchmark.html` | 独立 Benchmark 页面的 HTML | 否 |
| `styles.css` | 网站共享设计系统 | 否 |
| `assets/benchmark-icons/` | Suite / OOD 图标占位 | 仅首次替换或更新素材时 |
| `scripts/validate-data.cjs` | 可选的本地数据结构检查（Node.js） | 否 |

## 2. 新增一个 Baseline / 外部模型

### Step 1 — 确定评测协议和榜单

在 `benchmark-data.js` 中找到对应的结果数组：

| Protocol | Benchmark | 成绩数组 |
| --- | --- | --- |
| Per-Suite | HUMANO (ID) | `published.idResults.rows` |
| Per-Suite | HUMANO-Plus (OOD) | `published.oodResults.rows` |
| Joint | HUMANO (ID) | `benchmark.joint.id.rows` |
| Joint | HUMANO-Plus (OOD) | `benchmark.joint.ood.rows` |

四张榜单独立排名。Per-Suite 与 Joint 不混排；ID 与 OOD 不混排。只发布已经完成并允许公开的评测结果。当前 Joint 暂未发布，空数组会自动渲染待发布状态。

### Step 2 — 填写提交信息

在 `submissions` 中添加一个唯一的提交 ID（建议使用模型、协议和日期的组合），供同一批 ID/OOD 成绩共享。以下 `ExampleModel` 和所有成绩都是演示数据，**不要作为真实成绩提交**。

```js
"example-model-per-suite-2026-12-15": {
  "organization": "Example Research Team",
  "organizationShort": "Example Team",
  "date": "2026-12-15",
  "details": "Evaluation protocol, benchmark version, checkpoint and other relevant notes."
}
```

- `organization`：实际提供评测结果的团队，不一定是原模型开发团队。
- `organizationShort`：可选，表格中显示的简写；详情中仍显示完整名称。
- `date`：结果日期，使用 `YYYY-MM-DD`。
- `details`：建议记录真实评测设置、版本、checkpoint、试验次数、随机种子（如有）及其他需要说明的差异；不要猜测未知信息。
- 可选资源：`paper`（评测报告）、`modelUrl`（模型主页）、`modelPaper`（模型论文）、`code`、`checkpoint`。填写已验证的完整 `https://` 链接，无链接则省略。模型主页及代码也会出现在 Model 列下方；模型论文仅显示在点击模型后打开的详情卡片信息区。

同一模型跨协议、ID/OOD 共用的论文和机构 logo，统一在 `modelOrigins[模型名称]` 中填写 `modelPaper`、`name`、`source`、`logo`、`logoSource`。结果行或提交信息中的 `modelPaper` 可覆盖该模型的默认论文。logo 使用 `public/assets/model-logos/` 下的本地图片；保持 24px 圆环、18px 图片，π 的图片保持 12px。

如果只有一个结果，也可以把这些字段直接写在结果行内，不使用 `submissionId`；结果行同名字段会覆盖共享提交信息。新增模型不要复用原始论文 baseline 的提交 ID `technical-report-2026-11-30`，除非确实来自该报告。

### Step 3 — 添加聚合成绩

在 `published.idResults.rows` 末尾追加 ID 结果：

```js
{
  "model": "ExampleModel",
  "scores": [32.0, 36.0, 40.0, 44.0, 48.0, 30.0, 24.0, 26.0],
  "reportedAverage": 35.0,
  "submissionId": "example-model-per-suite-2026-12-15"
}
```

ID 的 `scores` 必须严格按照 `columns` 的顺序填写：

```text
Basic, Advanced, Spatial, Object, Movement, Goal, Long, Conditional
```

如果同时发布 OOD，在 `published.oodResults.rows` 追加：

```js
{
  "model": "ExampleModel",
  "scores": [25.0, 28.0, 30.0, 20.0, 35.0, 15.0, 22.0],
  "reportedAverage": 25.0,
  "submissionId": "example-model-per-suite-2026-12-15"
}
```

OOD 的顺序为：

```text
Distractor, Lighting, Background, Camera, Language, Sensor, Robot Init.
```

填写规则：

- 成绩使用 0–100 的数字（百分比，不是 0–1 的比例），不用 `%` 字符串。`0` 是真实的零分；未完成/未公开的数据使用 `null`。
- ID 有 8 个分项，OOD 有 7 个分项。页面使用 `reportedAverage` 作为已审核的综合成绩，不自行对显示值重新取平均。新增结果应遵守正式评测协议的聚合口径，保留发布记录中的数值。
- 同一个榜单内模型名称必须唯一；同一模型可以分别出现在不同协议或 ID/OOD 榜单中。如果要并列展示不同版本、checkpoint 或变体，给它们使用明确且唯一的名称。
- 不必手动排序，也不需要填写 Rank。缺少综合成绩或任一分项的行显示 `—`，不参与正式排名；完整结果按当前选中指标排名。
- 暂不公开逐任务成功率。不要把 per-task 数据或其他尚未公开的实验信息嵌入 `benchmark-data.js`、前端 HTML、脚本或静态资源。前端隐藏不等于数据保密。

### Step 4 — 发布 Recent Updates

在 `updatesFeed` 添加一条正式发布记录（不是把结果重复添加到成绩数组）：

```js
{
  "date": "2026-12-15",
  "type": "NEW MODEL",
  "title": "ExampleModel",
  "model": "ExampleModel",
  "organization": "Example Research Team",
  "protocol": "per-suite",
  "splits": ["id", "ood"],
  "averages": {
    "id": 35.0,
    "ood": 25.0
  }
}
```

- `date` 是公开发布更新的日期（不一定等于评测日期）。时间倒序自动排列；不用手动把新记录移到第一条。
- `model` 必须与目标榜单中 `model` 完全一致（含大小写与空格），用于点击定位。如果同一条更新包含两个榜单，模型名跳转到第一个匹配的榜单；点击各自的成绩/标签则跳转到该榜单。
- `protocol` 只使用 `per-suite` 或 `joint`。`splits` 只列实际发布的 `id`、`ood`；只发布 ID 时填 `["id"]`，并省略 `averages.ood`。
- `averages` 是发布时的历史成绩快照，应与该次发布的成绩一致。以后重测，不要回头覆盖旧记录的快照。没有已公开综合成绩时可省略该字段。
- 可选 `description` 补充必要信息、`url` 添加发布来源链接。批量发布或协议发布可以不填 `model`，使用 `title` 或 `displayTitle` 概括内容。
- 更新区默认从顶部显示最新记录，最大高度桌面 192px / 手机 184px。历史记录通过原生纵向滚动查看，无需修改 HTML 或添加分页。

## 3. 更新已有模型与发布 Joint

| 场景 | 结果数组 | `updatesFeed.type` |
| --- | --- | --- |
| 新模型 | 在对应榜单追加新行 | `NEW MODEL` |
| Benchmark 评测更新 | 更新对应榜单成绩 | `BENCHMARK UPDATE` |
| 同一模型重新评测 | 修改对应已有行；更新或引用新的提交信息 | `RESULTS UPDATE` |
| 发布 Joint 协议 | 向 `benchmark.joint.id.rows` / `.ood.rows` 填入审核通过的行 | `PROTOCOL RELEASE` |
| 批量首次发布基线 | 向对应榜单追加多行 | `BASELINE RELEASE` |

重新评测时保留模型名称（以便历史链接继续有效），替换对应成绩与元数据，并另加一条 `RESULTS UPDATE`，记录新成绩。旧更新快照保留，更新记录的链接定位的是该模型**当前**榜单行，不提供历史榜单重放。若确实要重命名或删除模型，需同步审查旧记录的 `model` 跳转目标；找不到目标时仅展示文本与快照。

发布 Joint 不需要改 Tab 或 JS。只填实际已发布的 split；另一侧无数据时保持待发布提示。若评测协议、数据版本或指标定义发生不兼容变化，先确定新旧成绩是否可比，避免将不同口径混入同一排行榜。

## 4. 排名与显示规则

- 默认按 `Avg.` 降序；任一分项可通过表头或 `Rank by` 选择排序。显示升序不改变名次含义，第一名始终为最高有效成绩。
- 同分采用竞赛排名，例如 `01, 01, 03`。前三名以金、银、铜数字索引显示（并列共享颜色）；第四名起是普通数字。搜索不会重新计算名次。
- 当前排序列使用对应 ID/OOD 的主题色；每列最优的完整成绩加粗。所有成绩保留原数据，显示一位小数。
- 点击模型名称查看 Capability / Generalization Profile、贡献团队、日期和资源。雷达图固定为 0–100%，缺失值不会当成 0。

## 5. 图标替换与主题色

### 5.1 专属图标

15 个 SVG 占位文件位于 `assets/benchmark-icons/`：

| `id/` | `ood/` |
| --- | --- |
| `basic.svg` | `distractor.svg` |
| `advanced.svg` | `lighting.svg` |
| `spatial.svg` | `background.svg` |
| `object.svg` | `camera.svg` |
| `movement.svg` | `language.svg` |
| `goal.svg` | `sensor.svg` |
| `long.svg` | `robot-init.svg` |
| `conditional.svg` | |

同名覆盖 SVG 即可；若使用 PNG/WebP，请修改 `benchmark-data.js` 中 `metricIcons` 的相应 `src` 路径，例如：

```js
"Basic": {
  "src": "assets/benchmark-icons/id/basic.png",
  "description": "Official suite definition goes here."
}
```

推荐透明背景、正方形、无内嵌文字的专属图标。页面以 28 × 28 CSS px 等比展示；`description` 可选，供悬浮提示显示正式定义。缺失图标会回退为字母占位。

### 5.2 配色

`benchmark.css` 中 `--lb-id` 继承共享 `styles.css` 的 `--accent`（当前为 `#555957`），`--lb-id-tint` 继承 `--soft`（当前为 `#e8e9e6`）。HUMANO-Plus 使用独立暖灰棕辅助色 `--lb-ood: #795d4b`，以及对应浅底色。若公司正式视觉规范更新，请优先调整网站共享变量；OOD 辅助色可单独调整。该选择依据此包内现有网站样式，不宣称是已核实的公司正式品牌色值。

排名的 `--rank-gold*` / `--rank-silver*` / `--rank-bronze*` 与榜单主题独立，避免排名颜色随 ID/OOD 切换。设计采用带细左边线的数字索引，不使用奖牌、奖杯或其他项目的排名组件。

## 6. 提交前检查

可选自动检查（需要 Node.js，无第三方依赖）：

```bash
node --check benchmark-data.js
node --check benchmark-app.js
node scripts/validate-data.cjs
```

检查脚本验证数据结构、分项数量、分值范围、重复模型名、提交 ID、更新跳转和快照字段；不能核实成绩是否真实，也不重算或校验正式聚合口径。

- [ ] 核对成绩来源、协议、版本和 Contributor；确认所有发布数据均可公开。
- [ ] 检查 ID/OOD 列序、`reportedAverage`、缺失值及新旧更新快照。
- [ ] 打开页面，分别切换 Per-Suite / Joint 和 ID / OOD，检查新增行与空榜单状态。
- [ ] 默认按 Avg. 排名；切换分项、升降序、搜索和并列时，名次正确。
- [ ] 检查模型详情、所有可用资源链接、能力雷达图；没有逐任务成绩。
- [ ] Recent Updates 最新条目在顶部，成绩摘要正确；点击模型和各 split 能定位，旧记录可滚动查看。
- [ ] 检查桌面和手机端，尤其横向滚动时 Rank / Model 固定列和图标可见性。
- [ ] 查看 `git diff`，确认没有无关的成绩、资源、页面或共享样式变更；提交 PR/部署后再验证线上效果。

日常更新建议只提交 `benchmark-data.js` 的相关修改（如果新增了公开资源，则同时提交相关资源）。不要为了新增模型修改表格渲染逻辑。

## 7. 整站合并

参阅本包 `README.md`。首页预览和独立榜单共用 `benchmark-data.js`；日常只改一份成绩。


## Integrated Vite website

In this checkout the shared data and benchmark scripts/styles live under `public/`. Edit `public/benchmark-data.js` to update both homepage and leaderboard. The homepage is the full HUMANO website; the package preview index is not used. Shared styles remain in `src/styles.css`. Build with `npm run build`.


### 当前图标状态

15 个字母占位已替换为 Overview 的 SVG 图标，直接引用 `public/assets/illustrations/task-suites/` 和 `ood-settings/`。`metricIcons` 已更新。第 5 节中的 SVG 占位说明描述的是原始整合包，不再代表当前素材。


## 2026-12-04 submissions

New results use `reportedAverage` for the submitted 100-task average and `averageBasis: "100 tasks"`. ID rows additionally store `suiteAverage` for the separately reported 8-suite average; this value appears in a separate sortable column, while the default ranking uses the 100-task average. ID uses `avg-task-bold.svg` and `avg-suite-bold.svg`; OOD uses the brown `avg-ood-bold.svg`. Baseline ID averages use the same two fields; OOD `reportedAverage` is the 100-task average. Baseline corrections do not require a new Updates entry. OOD scores follow the existing columns, not the order of an incoming table. Model and contributor metadata for these updates were provided by the maintainer; checkpoint, seeds and rollout counts were not supplied and are not inferred from the original baseline report.
