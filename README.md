# 乳品感官分层抗偏斜一致率内核 + 品控复检台

乳业品控中心的双人背对背盲测一致性内核，以及配套的复检派单台。

- **内核**（`dairy_agreement`）：自动忽略冗余推送与陈旧修订号，每份留样只取最新
  有效版号；分产品线求取**抗偏斜一致率**（Gwet's AC1），再对各产品线**均权汇总**
  得大区总分，杜绝大宗常温奶淹没小批量高危品类。
- **复检台**（`dairy_agreement.recheck`）：消费大区总分与数据版本，叠加**微生物留样
  封存锁**与**资深感官评审组空余工位**进行派单；对已落库派单做**防改查验**。

## 为什么是 AC1（而不是旧软件的 κ）

在留样合格率常年 >94%、双人吻合达 96% 的偏斜分布下，旧指标 Cohen's κ 的机会
一致项被极端边际支配，会塌陷到 ≈0.3；AC1 的机会一致项 `pe = 2·π·(1-π)` 与偏斜无
关，稳定给出 ≈0.96。

```
正常≈97%, 双人吻合≈96%, 四格 (950,20,20,10)
  旧指标 κ   = 0.3127   ← 误判为明显分歧
  新内核 AC1 = 0.9575   ← 正确反映高度默契
```

AC1 的解析性质（全部以 `fractions.Fraction` 精确计算）：

| 性质 | 结果 |
| --- | --- |
| 全同判定（哪怕整批清一色正常） | 精确 `1` |
| 正常/异味标签整体对换 | 不变 |
| 甲/乙席位互换 | 不变 |
| 双方各按半数概率随机乱猜 | 精确 `0` |
| 错序投递 / 分卷入库 | 不漂移 |

## 两条正交实现路径（得失相反）

| 路径 | 批算导入 | 单笔仲裁 | 堆内存 | 适用 |
| --- | --- | --- | --- | --- |
| `HashBackend`（哈希表 + 实时四格增量） | 较慢 | **O(1)**，微秒级 | 较高 | 仲裁频繁 |
| `ColumnBackend`（位压缩列存按大区排布） | **很快** | 随该区留样数增长 | 很低 | 批量灌入 |

两条路径对同一数据流产出**完全相同**的四格计数与分值（有等价性测试覆盖）。

## 快速开始

```python
from dairy_agreement import AgreementKernel, Sample

k = AgreementKernel("column")          # 或 "hash"
k.submit(Sample("L001", 0, "华东", "常温奶", 0, 0))   # 甲/乙均判正常
k.submit(Sample("L002", 0, "华东", "低温发酵乳", 1, 0))
k.arbitrate(Sample("L002", 1, "华东", "低温发酵乳", 1, 1))  # 仲裁更正（更高版号）

k.total("华东")            # 大区总分，Fraction
k.data_version             # 单调递增数据版本
k.line_scores("华东")      # 各产品线明细
k.pooled_region_ac1("华东")  # 旧式整区混算（蒙蔽演示用）
```

复检台：

```python
from dairy_agreement.recheck import RecheckStation

st = RecheckStation(k, workstations=1)
st.seal("华东")                      # 上微生物留样封存锁
d = st.evaluate("华东")              # -> Outcome.HOLD / DISPATCH / WAIT / RELEASE
st.evaluate("华东", data_version=old)  # 错绑旧版号 -> 停在常规放行
order = st.order(d.order_id)         # 按编号调查，含开单当刻分值快照
st.verify_order(d.order_id)          # 防改查验
```

## 命令行

```
python -m dairy_agreement.cli paradox   # 复现旧指标悖论
python -m dairy_agreement.cli demo      # 端到端小样
python -m dairy_agreement.cli bench     # 性能三道杠
python -m dairy_agreement.cli verify    # 运行验收测试
```

## 验收三道硬杠

| 杠 | 内容 | 测试文件 |
| --- | --- | --- |
| 第一杠 | 统计性质：偏斜悖论、均权防蒙蔽、全同为一、互换不变、盲猜归零、错序分卷、有理数精准 | `tests/test_statistical.py` |
| 第二杠 | 复检联控：跌破红线派单、旧版号放行、封存阻断、工位耗尽候补、邻区派单、防改查验 | `tests/test_recheck.py` |
| 第三杠 | 单核性能：150k < 2s、仲裁 < 1000µs、内存 < 128MB | `tests/test_performance.py` |

运行：

```
pytest -q
```

## 目录

```
dairy_agreement/
  metrics.py            # AC1 / Cohen κ / 分层均权，全部精确有理数
  model.py              # Sample 模型、顺序键、输入归一化
  kernel.py             # AgreementKernel：去重、版本、分层、均权、快照
  recheck.py            # RecheckStation：封存锁、工位、派单、防改
  backends/
    hash_backend.py     # 路径一：哈希表 + 实时四格增量
    column_backend.py   # 路径二：位压缩列存 + 按区重算
  testing/streams.py    # 合成数据流与偏斜场景
  bench.py              # 性能基准
  cli.py                # 命令行
tests/                  # 三道杠验收测试
```
