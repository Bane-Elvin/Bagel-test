# BAGEL 句子级余弦相似度实验设计

## 实验目标

本实验只关注 **余弦相似度**，不再考虑 CKA。

核心问题是：

- 参考 `scripts/bagel_cifar10_case_study.py` 的任务构造方式，BAGEL 在**图像理解任务**和**图像生成任务**上的完整序列表征，在输入层和输出层是否呈现出不同的相似度结构？
- 在样本级别上，理解侧和生成侧之间是否会出现接近“正交”的现象，也就是余弦相似度接近 `0`？

这里的分析单位不是“数据集平均值”，而是**单个样本对应的一条完整任务序列表示**。

## 关键定义修正

这里必须严格参考 `bagel_cifar10_case_study.py`，不能把“sentence-level”误解成“纯文本句子”。

在 BAGEL 中：

- **图像理解侧**不是纯文本，而是完整输入序列：
  - 图像理解路径产生的图像 token
  - 问题文本 token

- **图像生成侧**也不是纯文本，而是完整输入序列：
  - prompt 文本 token
  - 图像生成路径的 latent token

所以本实验真正比较的是：

- `understanding_input_rep`
- `understanding_output_rep`
- `generation_input_rep`
- `generation_output_rep`

这和 `bagel_cifar10_case_study.py` 的设计保持一致。

## 已核对的数据集角色

重新扫描 `/home/Datasets` 后，当前可用数据可以分成两类。

### 1. 图像理解数据集

这些数据集天然适合走 BAGEL 的 understanding 路径：

- `GQA`
  - 可用字段：`question`
  - 说明：只有图像理解任务，没有天然 generation prompt

- `VQAv2`
  - 可用字段：`question`

- `textvqa`
  - 可用字段：`question`

- `VizWiz-VQA`
  - 可用字段：`question`

### 2. 图像生成数据集

这些数据集天然适合走 BAGEL 的 generation 路径：

- `docci`
  - 可用字段：`description`
  - 特点：高质量长描述，适合作为复杂生成 prompt

- `BLIP3o-60k`
  - 已核对可直接使用的 prompt 来源：
    - `geneval_train.txt`
    - `dalle3.txt`
    - `mscoco_human.txt`

- `CC3M`
  - 可用字段：`caption`
  - 也可以作为生成侧补充来源

## 第一版推荐数据集

为了先做出一版结构清楚、热图可读的实验，建议优先使用：

### 图像理解侧

- `GQA`
- `VQAv2`
- `textvqa`

### 图像生成侧

- `docci`
- `BLIP3o-60k/geneval_train.txt`
- 可选补充：`BLIP3o-60k/dalle3.txt`

这样一来：

- 理解侧有 3 个来源
- 生成侧有 2 到 3 个来源

已经足够观察理解和生成之间是否存在明显的块状分离结构。

## 表征定义

对于每个样本，都只保留一条完整任务序列表示。

### 图像理解样本

按照 `bagel_cifar10_case_study.py` 的方式构造：

- 图像理解路径的图像 token
- question 文本 token

然后得到：

- `understanding_input_rep`
  - 对进入主干网络前的完整理解序列做 mean pooling

- `understanding_output_rep`
  - 对经过主干网络后的完整理解序列做 mean pooling

### 图像生成样本

按照 `bagel_cifar10_case_study.py` 的方式构造：

- prompt 文本 token
- 生成路径的 latent token

然后得到：

- `generation_input_rep`
  - 对进入主干网络前的完整生成序列做 mean pooling

- `generation_output_rep`
  - 对经过主干网络后的完整生成序列做 mean pooling

## 样本命名方式

热图横纵坐标使用：

- `数据集名 + 样本编号`

建议简写如下：

- 理解侧：
  - `GQA-u000`
  - `VQAv2-u001`
  - `TextVQA-u002`

- 生成侧：
  - `DOCCI-g000`
  - `BLIP3oS-g001`
  - `BLIP3oL-g002`

其中：

- `u` 表示 understanding 样本
- `g` 表示 generation 样本

## 热图设计

### 主热图

最终生成两张样本级余弦相似度热图：

- `input_cosine_heatmap.png`
- `output_cosine_heatmap.png`
- `input_cosine_heatmap_spd2.png`
- `output_cosine_heatmap_spd2.png`
- `input_cosine_heatmap_spd5.png`
- `output_cosine_heatmap_spd5.png`

其中：

- `spd2` 表示每个数据集采样 `2` 个样本
- `spd5` 表示每个数据集采样 `5` 个样本
- 不带后缀的 PNG 会保留为最近一次运行的兼容文件名

每个格子表示：

- 一个样本的任务表示
- 与另一个样本的任务表示
- 之间的余弦相似度

### 坐标排序方式

热图坐标建议按数据来源分组排序：

1. `GQA`
2. `VQAv2`
3. `textvqa`
4. `docci`
5. `BLIP3o-short`
6. 可选 `BLIP3o-long`

这样块状结构最容易观察。

### 预期观察

如果 BAGEL 的任务表征确实存在理解/生成分离，那么热图里会更可能出现：

- 理解-理解区域相似度相对更高
- 生成-生成区域相似度相对更高
- 理解-生成跨块区域相似度更低

如果存在接近“正交”的现象，那么跨块区域会更接近 `0`。

## 量化统计

除了热图之外，还需要输出块级统计结果。

把全部样本对分成三类：

- `UU`：理解 vs 理解
- `GG`：生成 vs 生成
- `UG`：理解 vs 生成

分别在 input 和 output 两层统计：

- 平均余弦相似度
- 标准差
- 中位数
- 25/75 分位数
- 落在 `[-0.05, 0.05]` 区间内的比例

最后这个比例用来近似衡量“接近正交”的程度。

## 采样方案

为了让第一版热图可读，建议：

- 默认每个理解数据源采样 `2` 个样本
- 默认每个生成数据源采样 `2` 个样本
- 如果需要更密一些的对照图，再额外运行每个数据集 `5` 个样本的版本

如果先使用 5 个数据源、且每个数据集采样 `2` 个样本，总样本数就是：

- `10` 个样本

对应的余弦矩阵大小为：

- `10 x 10`

这个尺寸更适合在论文图或报告图里直接观察块结构。

如果改成每个数据集 `5` 个样本，并使用 6 个数据源，则会变成：

- `30 x 30`

这个版本也建议保留，作为更密集的补充图。

## 本实验真正检验的内容

这个实验不是在问“文本句子本身像不像”，而是在问：

- BAGEL 对完整的理解任务序列
- 和完整的生成任务序列

在输入层与输出层上，是否形成了不同的表示空间结构。

也就是说，本实验检验的是：

- BAGEL 是否学习到了一个统一共享的任务空间
- 还是形成了相对分离的理解空间与生成空间

## 为什么 GQA 不能被当作生成数据集

这一点需要特别明确：

- `GQA` 是图像问答/视觉推理数据
- 它有图像、问题、答案
- 但它没有天然的 text-to-image prompt

所以在第一版干净实验里：

- `GQA` 只能用于 understanding 侧
- 不应该直接混入 generation 侧

## 计划输出文件

后续代码实现后，建议输出：

- `input_cosine_heatmap.png`
- `output_cosine_heatmap.png`
- `input_cosine_heatmap_spd2.png`
- `output_cosine_heatmap_spd2.png`
- `input_cosine_heatmap_spd5.png`
- `output_cosine_heatmap_spd5.png`
- `input_cosine_matrix.csv`
- `output_cosine_matrix.csv`
- `sample_metadata.csv`
- `block_summary.csv`

其中 `sample_metadata.csv` 至少包含：

- 全局样本索引
- 数据集名称
- 任务类型
- 原始文本
- 数据来源文件

## 第一版最小实现范围

第一版实现建议只做以下内容：

1. 从以下来源抽样：
   - `GQA`
   - `VQAv2`
   - `textvqa`
   - `docci`
   - `BLIP3o-60k/geneval_train.txt`

2. 按 `bagel_cifar10_case_study.py` 的方式构造：
   - understanding sequence
   - generation sequence

3. 计算：
   - `understanding_input_rep`
   - `understanding_output_rep`
   - `generation_input_rep`
   - `generation_output_rep`

4. 计算全部样本对的余弦相似度

5. 输出：
   - 两张热图
   - 两个矩阵 CSV
   - 一个块级统计表

这是目前最干净、最稳妥的第一版实验设计。
