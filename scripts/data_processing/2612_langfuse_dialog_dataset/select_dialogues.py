"""按轮次分层抽样，把合并后的对话压缩到指定总轮次（默认 3 万轮）。

压缩策略：
- 9 轮及以上对话全部保留（长对话稀缺，不再抽样）
- 2-3 轮：只保留少量开场/转人工场景
- 4-5、6-8 轮：中等比例保留
- 以"一通对话"为单位抽样，不拆分轮次；桶内随机打乱后按配额累加轮次

用法：
    python3 select_dialogues.py \
        -i langfuse_dialogues_merged.xlsx \
        -o dialogues_30k.xlsx

实际抽样结果（seed=42，源数据 22,391 通 / 86,296 轮 → 4,817 通 / 29,995 轮）：
    轮次桶   原轮次   保留轮次   保留比例   轮次占比（原→新）
    2-3      31,057   2,999      9.7%       36.0% → 10.0%
    4-5      21,931   4,997      22.8%      25.4% → 16.7%
    6-8      18,129   6,820      37.6%      21.0% → 22.7%
    9-12     11,650   11,650     100%       13.5% → 38.8%
    13+      3,529    3,529      100%       4.1%  → 11.8%
    合计     86,296   29,995     —          —
"""

import argparse
import os

import numpy as np
import pandas as pd

# 轮次分桶：(左开, 右闭]
BUCKETS = [(1, 3, "2-3"), (3, 5, "4-5"), (5, 8, "6-8"), (8, 12, "9-12"), (12, np.inf, "13+")]
# 各桶目标轮次，和默认 30000 轮
DEFAULT_TARGETS = {"2-3": 3000, "4-5": 5000, "6-8": 6821, "9-12": 11650, "13+": 3529}

GREETING_MARK = "AI智能客服"


def assign_bucket(turn_count):
    for low, high, label in BUCKETS:
        if low < turn_count <= high:
            return label
    return None


def sample_by_bucket(df, targets, seed=42):
    """桶内随机打乱后贪心累加，保证每桶不超过目标轮次。"""
    picked = []
    for label, target in targets.items():
        sub = df[df["bucket"] == label]
        available = int(sub["turn_count"].sum())
        if available <= target:
            picked.append(sub)
            print(f"[{label}] 现有 {len(sub)} 通 / {available} 轮，全部保留")
            continue

        sub = sub.sample(frac=1.0, random_state=seed)
        chosen, used = [], 0
        for _, row in sub.iterrows():
            if used + row["turn_count"] <= target:
                chosen.append(row)
                used += row["turn_count"]
        picked.append(pd.DataFrame(chosen))
        print(f"[{label}] 现有 {len(sub)} 通 / {available} 轮，抽样 {len(chosen)} 通 / {used} 轮（目标 {target}）")
    return pd.concat(picked, ignore_index=True) if picked else df.iloc[0:0]


def verify(out, total_limit):
    problems = []
    total_turns = int(out["turn_count"].sum())
    if total_turns > total_limit:
        problems.append(f"总轮次超限：{total_turns} > {total_limit}")
    if out["sessionId"].duplicated().any():
        problems.append("存在重复 sessionId")
    for _, row in out.iterrows():
        lines = str(row["对话内容"]).split("\n")
        if not any(GREETING_MARK in line for line in lines):
            problems.append(f"缺客服开场白：{row['sessionId']}")
            continue
        speakers = ["客户" if line.startswith("客户：") else "客服" if line.startswith("客服：") else "?" for line in lines]
        if "?" in speakers:
            problems.append(f"存在无法识别的发言行：{row['sessionId']}")
        elif len(lines) not in (2 * int(row["turn_count"]), 2 * int(row["turn_count"]) - 1):
            problems.append(f"行数与轮次不匹配：{row['sessionId']}")
        elif any(a == b for a, b in zip(speakers, speakers[1:])):
            problems.append(f"客户/客服未交替：{row['sessionId']}")

    print("=" * 60)
    print(f"会话数：{len(out)}")
    print(f"总轮次：{total_turns}（上限 {total_limit}）")
    print(out.groupby("bucket", observed=True)["turn_count"].agg(["count", "sum"]))
    if problems:
        print(f"[未通过] 发现 {len(problems)} 个问题，前 5 个：")
        for p in problems[:5]:
            print(" -", p)
    else:
        print("[通过] 抽样结果校验无误：无重复会话、均含开场白、客户/客服交替、行数与轮次匹配")
    return not problems


def main(argv=None):
    parser = argparse.ArgumentParser(description="按轮次分层抽样对话数据")
    parser.add_argument("-i", "--input", required=True, help="输入 xlsx（合并后的对话表）")
    parser.add_argument("-o", "--output", help="输出 xlsx，默认在输入同目录生成 dialogues_30k.xlsx")
    parser.add_argument("--total", type=int, default=30000, help="目标总轮次，默认 30000")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args(argv)

    output = args.output or os.path.join(
        os.path.dirname(os.path.abspath(args.input)), "dialogues_30k.xlsx"
    )

    df = pd.read_excel(args.input)
    df = df[df["turn_count"].notna()].copy()
    df["turn_count"] = df["turn_count"].astype(int)
    df["bucket"] = df["turn_count"].map(assign_bucket).astype("str")

    targets = dict(DEFAULT_TARGETS)
    diff = args.total - sum(targets.values())
    # 目标轮次变化时，差额全部由 6-8 轮桶吸收
    targets["6-8"] += diff

    print(f"读取文件：{args.input}，行数：{len(df)}，总轮次：{int(df['turn_count'].sum())}")
    out = sample_by_bucket(df, targets, seed=args.seed)
    ok = verify(out, args.total)
    if not ok:
        return 1

    out = out.drop(columns=["bucket"])
    out.to_excel(output, index=False)
    print(f"已写出：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
