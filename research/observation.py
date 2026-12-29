"""三个合成数学反例。仅使用 Python 3 标准库，唯一的文件操作为写出结果表。

在脚本目录运行 python observation.py，或 python observation.py 输出文件.csv。
只使用人为给定的数值，不采集任何设备、账户或游戏信息，不估计真实系统参数。
"""
import argparse
import csv
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path


def verify(valid, label):
    if not valid:
        raise ArithmeticError("反例核算未通过：" + label)


def display(rate):
    """仅展示时取近似值。涉及不等号的行另设关系栏，分数栏始终保留精确值。"""
    with localcontext() as ctx:
        ctx.prec = 40
        value = Decimal(rate.numerator) / Decimal(rate.denominator)
        if 0 < value < Decimal("1e-8"):
            return format(value, ".11E")
        return f"{value * 100:.2f}%"


def row(group, case, indicator, n, denominator, unit, meaning, relation="="):
    verify(0 <= n <= denominator and denominator > 0, indicator)
    ratio = Fraction(n, denominator)
    return (group, case, indicator, f"{n:,} / {denominator:,} {unit}", relation,
            display(ratio), meaning)


def strings():
    # 比较两条独立字符串的相同位置。先固定第一条，再条件计算第二条。
    group = "一、字符串重合"
    length, alphabet = 64, 16
    first, last = 10, 30  # 自一计数，包含两个端点。
    width = len(range(first, last + 1))
    windows = length - width + 1
    verify((width, windows) == (21, 44), "闭区间长度与窗口数")
    single = Fraction(alphabet, alphabet * alphabet)
    fixed = single ** width
    upper = min(Fraction(1), windows * fixed)
    # 第二种计数法：固定 21 位，余下的 43 位可任意取值。
    verify(fixed == Fraction(alphabet ** (length - width), alphabet ** length)
           == Fraction(1, 2 ** 84), "预先指定片段")
    verify(upper == Fraction(44, 2 ** 84), "同位窗口联合上界")
    verify(length * single == 4 and single == Fraction(625, 10000), "期望逐位重合率")
    case = "两串独立，串内各位独立均匀"
    yield row(group, case, "预先指定第 10 至 30 位全部同位相同", 1, alphabet ** width,
              "种等可能片段", "两串各长 64 个十六进制字符。没有事后挑选位置。")
    yield row(group, case, "至少一个连续 21 位同位窗口全部相同", windows, alphabet ** width,
              "份等概率质量", "44 个窗口可能重叠。此行是并集上界，不是精确概率，也不含错位比较。", "≤")
    yield row(group, case, "任一预先指定位置相同", 1, alphabet, "种等可能字符",
              "只比较相同位置。")
    yield row(group, case, "期望逐位重合率", 4, length, "个位置",
              "期望有 4 个位置相同，不代表每一对都恰好有 4 个位置相同。")
    yield row(group, "两串共用完全相同的固定头部", "第 10 至 30 位全部同位相同",
              1, 1, "个确定结果", "固定头部至少覆盖前 30 位。只保证该片段相同，不能推出两串相同。")


def mixture():
    group = "二、混合偏差"
    strata = ("短场", "长场")
    rates = (Fraction(1, 100), Fraction(9, 100))
    scenarios = (("未达到里程碑", (900, 100), 18), ("达到里程碑", (100, 900), 82))
    checks = []
    for name, counts, expected in scenarios:
        cases = []
        for stratum, count, rate in zip(strata, counts, rates):
            events = count * rate
            verify(events.denominator == 1, "合成层内事件数")
            cases.append(int(events))
            yield row(group, name, stratum + "事件率", int(events), count, "场",
                      "只在本组、本时长层内计算。两组同一层的事件率相同。")
        pooled = Fraction(sum(cases), sum(counts))
        verify(pooled == Fraction(expected, 1000), "组内汇总率")
        yield row(group, name, "原始汇总事件率", sum(cases), sum(counts), "场",
                  "两组的时长构成不同。所有场次及里程碑均为虚构。")
        observed_rates = [Fraction(n, size) for n, size in zip(cases, counts)]
        standardized = sum(observed_rates) / 2
        verify(standardized == Fraction(1, 20), "等比例标准化事件率")
        checks.append((observed_rates, standardized, pooled))
        yield row(group, name, "按相同时长构成标准化", int(standardized * 1000), 1000,
                  "个标准场次", "短场、长场各占一半。分子是换算的期望数，不是额外观测。")
    verify(checks[0][:2] == checks[1][:2], "逐层与标准化结果一致")
    verify(checks[1][2] - checks[0][2] == Fraction(64, 1000), "汇总率相差 6.4 个百分点")


def attribution():
    group = "三、原因不可辨识"
    total, observed = 1000, 30
    alternatives = [(30, 0), (0, 30), (15, 15)]
    external = set()
    for i, (history, environment) in enumerate(alternatives, 1):
        case = f"假想世界 {i}"
        verify(history + environment == observed, "两类互斥且在模型内穷尽已处置例")
        yield row(group, case, "历史原因 H 占已处置例", history, observed, "例已处置",
                  "假定的内部归因，外部观察者不可见。")
        yield row(group, case, "环境原因 E 占已处置例", environment, observed, "例已处置",
                  "假定的内部归因，外部观察者不可见。")
        external.add(Fraction(history + environment, total))
        yield row(group, case, "外部可见处置率", history + environment, total, "例总样本",
                  "仅观察总数不能区分内部归因。三个世界是替代假设，不能相加。")
    verify(len(set(alternatives)) == 3 and external == {Fraction(3, 100)}, "三种配分产生同一外观")


def main():
    parser = argparse.ArgumentParser(description="离线复算三项数学反例，写出 UTF-8 CSV。")
    parser.add_argument("output", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data" / "counterexamples.csv",
                        help="目标 CSV 路径，已有同名结果会被替换")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".csv":
        parser.error("请指定 .csv 结果文件")
    table = [*strings(), *mixture(), *attribution()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("数学反例", "合成情景", "指标", "分子 / 分母及单位", "关系", "结果", "解释与限制"))
        writer.writerows(table)
    print(f"复算完成，共 {len(table)} 条合成结果。仅作教学反例，不代表实际系统。")


if __name__ == "__main__":
    main()
