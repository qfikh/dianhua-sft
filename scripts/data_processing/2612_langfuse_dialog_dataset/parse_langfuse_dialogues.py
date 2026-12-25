#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
解析 Langfuse 导出的对话 Excel（Observations 表），按 sessionId 合并成多轮对话。

数据说明：
    导出文件中每一行是一条 observation（span），同一个 traceId 下的多行属于同一轮对话。
    每轮对话取其中的 workflow 行（sys.query 非空的那行）：startTime / sys.query / output.answer / sessionId。

提取字段：
    startTime   —— 该轮对话开始时间
    sys.query   —— 客户说的话，为空时取空字符串
    output      —— dify 回复的 JSON（字典），取其中的 answer 字段作为客服回复
    sessionId   —— 会话 id

丢弃规则（任一满足即视为无用对话丢弃）：
    1. sys.query 为空字符串（或 None）
    2. output 中没有 answer 字段
    3. answer 字段取值为空

合并规则：
    保留的轮次按 sessionId 分组，组内按 startTime 升序排列，每轮依次拼接为：
        客户：{sys.query}
        客服：{answer}
    多轮之间用换行连接，形成一个"对话内容"字段。
    若会话开头是"客户：你好"，则去掉这一句；品牌名（梅赛德斯奔驰/梅赛德斯-奔驰/梅赛德斯/奔驰/Mercedes/Benz）统一脱敏为"某品牌"。
    客服回复中的动作标签（#转人工#/#转道路救援#/#转投诉#/#挂断#）会被剔除，仅保留原句。
    去掉客套话后只剩一方发言、没有交互的会话（如只有一句客服问候）整体丢弃。
    不含客服开场白"我是某品牌AI智能客服"的会话属于中途片段，也整体丢弃。

用法：
    python parse_langfuse_dialogues.py -i <excel文件或目录> [-o 输出.xlsx/.csv/.jsonl]
    例如：
    python parse_langfuse_dialogues.py -i /data/langfuse_exports -o /data/langfuse_dialogues_merged.xlsx
"""

import argparse
import glob
import json
import os
import re
import sys

import pandas as pd


# 列名兼容（不同版本导出的表头可能有细微差异）
COLUMN_ALIASES = {
    "traceId": ["traceId", "trace_id", "trace.id"],
    "startTime": ["startTime", "start_time"],
    "query": ["sys.query", "sys_query"],
    "output": ["output"],
    "sessionId": ["sessionId", "session_id"],
}

# 最终输出的列名
DIALOGUE_COLUMN = "对话内容"

# 会话开头的客套话，直接去掉
DROP_OPENING_LINE = "客户：你好"
# 完整的一通对话必须包含客服开场白（品牌已脱敏），兼容"我是某品牌的AI智能客服"等写法
GREETING_RE = re.compile(r"我是某品牌[\s的]*AI智能客服")
# 品牌脱敏：按顺序替换，长词优先（避免"梅赛德斯-奔驰"被拆成"梅赛德斯某品牌"）
BRAND_REPLACEMENTS = [
    (r"梅赛德斯[\s\-－—–‑−]*奔驰", "某品牌"),
    (r"梅赛德斯", "某品牌"),
    (r"Mercedes[\s\-－—–‑−]*Benz", "某品牌"),
    (r"Mercedes", "某品牌"),
    (r"Benz", "某品牌"),
    (r"奔驰", "某品牌"),
]

# 客服话术中的动作标签（如 "#转人工#"），属于系统控制标记，不属于给客户的回复内容，需剔除。
# 注意：这里用白名单精确匹配，避免把地址中的"14#楼、15#楼"之类的写法误删。
ACTION_TAGS = ("#转人工#", "#转道路救援#", "#转投诉#", "#挂断#")
ACTION_TAG_RE = re.compile(r"\s*(?:" + "|".join(re.escape(tag) for tag in ACTION_TAGS) + r")\s*")


def resolve_columns(df):
    """把别名映射成统一列名，返回 {标准名: 实际列名}，缺列则报错。"""
    resolved = {}
    normalized = {str(c).strip().lower().replace("_", "").replace(".", ""): c for c in df.columns}
    for std_name, aliases in COLUMN_ALIASES.items():
        actual = None
        for alias in aliases:
            if alias in df.columns:
                actual = alias
                break
        if actual is None:
            key = aliases[0].strip().lower().replace("_", "").replace(".", "")
            actual = normalized.get(key)
        if actual is None:
            raise ValueError(f"缺少必要列：{aliases[0]}，当前表头：{list(df.columns)}")
        resolved[std_name] = actual
    return resolved


def to_text(value):
    """把单元格转成干净字符串，None/NaN 统一成空字符串。"""
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def to_inline_text(value):
    """
    转成单行文本：内部换行（如 answer 里的空行/多段）压成一个空格，
    保证合并后每轮严格是"客户：xxx" / "客服：xxx" 各一行；
    同时剔除 #转人工# 等动作标签，并做品牌脱敏。
    """
    text = re.sub(r"[\r\n]+", " ", to_text(value))
    # 去掉客服话术中的动作标签（#转人工# / #转道路救援# / #转投诉# / #挂断#）
    text = ACTION_TAG_RE.sub("", text).strip()
    for pattern, new in BRAND_REPLACEMENTS:
        text = re.sub(pattern, new, text, flags=re.IGNORECASE)
    return text


def parse_answer(raw_output):
    """
    从 output 中解析 answer。
    返回 (状态, answer)，状态取值：ok / bad_json / no_answer / empty_answer。
    """
    if isinstance(raw_output, dict):
        data = raw_output
    else:
        text = to_text(raw_output)
        if not text:
            return "no_answer", ""
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return "bad_json", ""
    if not isinstance(data, dict) or "answer" not in data:
        return "no_answer", ""
    answer = to_inline_text(data.get("answer"))
    if not answer:
        return "empty_answer", ""
    return "ok", answer


def list_source_files(input_path):
    """展开输入路径：支持单个文件、目录、通配符，并跳过已生成的抽取/合并结果。"""
    if os.path.isdir(input_path):
        paths = sorted(glob.glob(os.path.join(input_path, "*.xlsx")))
    elif any(ch in input_path for ch in "*?["):
        paths = sorted(glob.glob(input_path))
    else:
        paths = [input_path]

    paths = [
        path
        for path in paths
        if not os.path.basename(path).endswith("_extract.xlsx")
        and not os.path.basename(path).startswith("langfuse_dialogues_merged")
    ]
    if not paths:
        raise FileNotFoundError(f"未找到可读取的 Excel 文件：{input_path}")
    return paths


def read_table(path):
    # 默认读取第一个 sheet（Langfuse 导出的 sheet 名为 Observations）
    df = pd.read_excel(path, sheet_name=0, dtype=str)
    df["__source_file"] = os.path.basename(path)
    return df


def extract_turns(df, stats):
    """
    一轮对话对应一个 traceId：从该 traceId 的多行 observation 中，
    挑选 sys.query 非空的那行（workflow 根节点）作为这一轮的记录。
    """
    cols = resolve_columns(df)
    df = df.rename(
        columns={
            cols["traceId"]: "traceId",
            cols["startTime"]: "startTime",
            cols["query"]: "sys.query",
            cols["output"]: "output",
            cols["sessionId"]: "sessionId",
        }
    )

    df["_ts"] = pd.to_datetime(df["startTime"], errors="coerce")
    df["_query"] = df["sys.query"].map(to_inline_text)
    df["_session"] = df["sessionId"].map(to_text)

    turns = []
    for trace_id, group in df.groupby("traceId", sort=False):
        # 同一 trace 只有根节点（workflow）带 sys.query，其它 span 为空
        candidates = group[group["_query"].str.len() > 0]
        if candidates.empty:
            stats["empty_query"] += 1
            continue

        # 理论上只有一行，若有多行取最早开始的那行
        row = candidates.sort_values("_ts", na_position="last").iloc[0]

        status, answer = parse_answer(row["output"])
        if status == "bad_json":
            stats["bad_output_json"] += 1
            continue
        if status == "no_answer":
            stats["no_answer"] += 1
            continue
        if status == "empty_answer":
            stats["empty_answer"] += 1
            continue

        session_id = row["_session"]
        if not session_id:
            # sessionId 缺失时，退化为用 traceId 单独成组，避免不同会话被错误合并
            session_id = trace_id
            stats["missing_session"] += 1

        turns.append(
            {
                "traceId": trace_id,
                "sessionId": session_id,
                "startTime": row["startTime"],
                "_ts": row["_ts"],
                "query": row["_query"],
                "answer": answer,
            }
        )

    return turns, df


def has_both_speakers(lines):
    """判断对话是否同时包含客户和客服的发言：只有一句问候等单方发言视为无效对话。"""
    speakers = {line.split("：", 1)[0] for line in lines if line}
    return "客户" in speakers and "客服" in speakers


def merge_by_session(turns, stats=None):
    """按 sessionId 分组，组内按 startTime 升序拼接成对话文本。"""
    if not turns:
        return pd.DataFrame(columns=["sessionId", "start_time", "end_time", "turn_count", DIALOGUE_COLUMN])

    turn_df = pd.DataFrame(turns)
    dialogues = []
    for session_id, group in turn_df.groupby("sessionId", sort=False):
        group = group.sort_values("_ts", na_position="last")
        lines = []
        for _, row in group.iterrows():
            # 每轮先客户提问、再客服回复
            lines.append(f"客户：{row['query']}")
            lines.append(f"客服：{row['answer']}")
        # 会话开头的"客户：你好"客套话去掉，保留客服的问候回复
        if lines and lines[0] == DROP_OPENING_LINE:
            lines = lines[1:]
        # 去掉客套话后只剩客服问候、没有客户发言的会话（无交互），直接丢弃
        if not has_both_speakers(lines):
            if stats is not None:
                stats["single_speaker"] = stats.get("single_speaker", 0) + 1
            continue
        # 不含客服开场白的对话属于中途片段（缺开头），整通丢弃
        if not any(GREETING_RE.search(line) for line in lines):
            if stats is not None:
                stats["no_greeting"] = stats.get("no_greeting", 0) + 1
            continue
        dialogues.append(
            {
                "sessionId": session_id,
                "start_time": group["startTime"].iloc[0],
                "end_time": group["startTime"].iloc[-1],
                "turn_count": len(group),
                DIALOGUE_COLUMN: "\n".join(lines),
            }
        )

    return pd.DataFrame(dialogues)


def verify_result(df, turns, result, stats, source_traces=None):
    """
    对提取结果做自检，用于验证"解析 + 合并"是否正确、是否完整。
    检查项：
        1. 源文件每个 trace 都被处理到（有效轮次 + 丢弃轮次 = 源 trace 数）
        2. 每个 trace 只有一行非空 sys.query，且取到的 answer 确实来自 output.answer
        3. 输入与输出会话数一致（只有一方发言的会话已按规则过滤）
        4. 每个会话的对话文本与按 startTime 排序后的轮次完全一致（含时间、轮次）
        5. "客户/客服" 行交替、每轮两行
    df 为 None 时（多文件流式合并）跳过依赖原始行的第 2、3 项。
    返回问题列表，为空表示全部通过。
    """
    print("\n" + "=" * 60)
    print("结果自检")
    print("=" * 60)
    problems = []

    # 1. trace 覆盖
    if source_traces is None:
        source_traces = df["traceId"].nunique()
    discarded = (
        stats["empty_query"]
        + stats["bad_output_json"]
        + stats["no_answer"]
        + stats["empty_answer"]
        + stats.get("duplicate_trace", 0)
    )
    if len(turns) + discarded != source_traces:
        problems.append(f"trace 覆盖不完整：有效 {len(turns)} + 丢弃 {discarded} != 源 trace {source_traces}")
    else:
        print(f"[通过] trace 覆盖：有效 {len(turns)} + 丢弃 {discarded} = 源 trace {source_traces}")

    if df is not None:
        # 2. 每个 trace 的非空 sys.query 行唯一性
        query_rows = df[df["_query"].str.len() > 0]
        multi = query_rows.groupby("traceId").size()
        multi = multi[multi > 1]
        if len(multi) > 0:
            problems.append(f"{len(multi)} 个 trace 存在多行非空 sys.query，脚本只取最早一行，请确认：{list(multi.index[:5])}")
        else:
            print("[通过] 每个 trace 仅一行非空 sys.query")

        # 3. answer 来源核对：重新从源行 output 中解析 answer，与提取结果比对
        mismatch = 0
        for turn in turns:
            rows = query_rows[query_rows["traceId"] == turn["traceId"]]
            row = rows.sort_values("_ts", na_position="last").iloc[0]
            try:
                value = json.loads(to_text(row["output"])).get("answer")
            except (json.JSONDecodeError, AttributeError):
                value = None
            if to_inline_text(value) != turn["answer"]:
                mismatch += 1
        if mismatch:
            problems.append(f"{mismatch} 条 answer 与源 output.answer 不一致")
        else:
            print(f"[通过] {len(turns)} 条 answer 均与源 output.answer 一致")

    # 4. 逐会话重建预期文本（单方发言、无交互的会话已被过滤，不参与比对）
    expected_map = {}
    bad_sessions = []
    format_bad = []
    turn_df = pd.DataFrame(turns).sort_values("_ts", na_position="last") if turns else None
    for session_id, group in (turn_df.groupby("sessionId", sort=False) if turns else []):
        expected_lines = []
        for _, row in group.iterrows():
            expected_lines.append(f"客户：{row['query']}")
            expected_lines.append(f"客服：{row['answer']}")
        if expected_lines and expected_lines[0] == DROP_OPENING_LINE:
            expected_lines = expected_lines[1:]
        if not has_both_speakers(expected_lines):
            continue
        if not any(GREETING_RE.search(line) for line in expected_lines):
            continue
        expected_map[session_id] = ("\n".join(expected_lines), group)

    # 5. 会话数一致
    result_sessions = set(result["sessionId"]) if not result.empty else set()
    if set(expected_map) != result_sessions:
        problems.append(f"会话集合不一致：输入 {len(expected_map)} 个，输出 {len(result_sessions)} 个")
    else:
        print(
            f"[通过] 会话数一致：{len(expected_map)}"
            f"（已过滤只有一方发言的会话 {stats.get('single_speaker', 0)} 个、"
            f"缺客服开场白的会话 {stats.get('no_greeting', 0)} 个）"
        )

    # 6. 逐会话重建比对（内容、顺序、时间、轮次）
    for session_id, (expected, group) in expected_map.items():
        matched = result[result["sessionId"] == session_id]
        if len(matched) != 1:
            bad_sessions.append(session_id)
            continue
        record = matched.iloc[0]
        if (
            record[DIALOGUE_COLUMN] != expected
            or int(record["turn_count"]) != len(group)
            or str(record["start_time"]) != str(group["startTime"].iloc[0])
            or str(record["end_time"]) != str(group["startTime"].iloc[-1])
        ):
            bad_sessions.append(session_id)
            continue

        lines = record[DIALOGUE_COLUMN].split("\n")
        # 开头客套话被去掉后，会话可能以"客服："开头
        start = 1 if lines and lines[0].startswith("客服：") else 0
        if len(lines) != 2 * len(group) - start:
            format_bad.append(session_id)
        else:
            for i in range(start, len(lines)):
                prefix = "客户：" if (i - start) % 2 == 0 else "客服："
                if not lines[i].startswith(prefix):
                    format_bad.append(session_id)
                    break

    if bad_sessions:
        problems.append(f"{len(bad_sessions)} 个会话内容与源数据重建结果不一致：{bad_sessions[:5]}")
    else:
        print(f"[通过] {len(result)} 个会话内容与源数据重建结果逐字一致")

    if format_bad:
        problems.append(f"{len(format_bad)} 个会话格式异常（客户/客服未交替或轮次不符）：{format_bad[:5]}")
    else:
        print("[通过] 每个会话均为 客户/客服 交替，行数与轮次匹配")

    if problems:
        print("\n[未通过] 发现问题：")
        for item in problems:
            print(f" - {item}")
    else:
        print("\n[全部通过] 解析与合并结果校验无误")
    return problems


def save_result(result, output_path):
    suffix = os.path.splitext(output_path)[1].lower()
    if suffix == ".jsonl":
        with open(output_path, "w", encoding="utf-8") as f:
            for record in result.to_dict(orient="records"):
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    elif suffix == ".csv":
        result.to_csv(output_path, index=False, encoding="utf-8-sig")
    else:
        result.to_excel(output_path, index=False)
    print(f"已输出：{output_path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="解析 Langfuse 导出的对话 Excel，按 sessionId 合并成多轮对话")
    parser.add_argument("-i", "--input", required=True, help="Excel 文件路径、目录（批量读取目录下所有 xlsx）或通配符")
    parser.add_argument("-o", "--output", default=None, help="输出文件，支持 .xlsx/.csv/.jsonl，默认与输入同目录")
    parser.add_argument("--verify", action="store_true", help="输出后对解析/合并结果做自检，打印每项校验是否通过")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    paths = list_source_files(args.input)

    stats = {
        "empty_query": 0,
        "bad_output_json": 0,
        "no_answer": 0,
        "empty_answer": 0,
        "missing_session": 0,
        "duplicate_trace": 0,
        "single_speaker": 0,
        "no_greeting": 0,
    }

    if len(paths) == 1:
        # 单文件：保留原始表用于逐行自检
        df = read_table(paths[0])
        print(f"读取文件：{paths[0]}，行数：{len(df)}")
        turns, df = extract_turns(df, stats)
        source_traces = df["traceId"].nunique()
    else:
        # 多文件（目录/通配符）：逐个读取提取，只保留轮次结果，避免百万行同时驻留内存
        turns = []
        source_traces = 0
        for path in paths:
            df = read_table(path)
            try:
                file_turns, df_norm = extract_turns(df, stats)
            except ValueError as exc:
                print(f"跳过非对话文件：{path}（{exc}）")
                continue
            source_traces += df_norm["traceId"].nunique()
            turns.extend(file_turns)
            print(f"读取文件：{path}，行数：{len(df)}，有效轮次：{len(file_turns)}")
            del df, df_norm
        df = None

    # 同一个 traceId 可能出现在多个导出文件里，按 traceId 去重（保留最早一轮）
    if turns:
        before = len(turns)
        turns = (
            pd.DataFrame(turns)
            .sort_values("_ts", na_position="last")
            .drop_duplicates(subset="traceId", keep="first")
            .to_dict(orient="records")
        )
        if len(turns) != before:
            stats["duplicate_trace"] = before - len(turns)
            print(f"跨文件重复 trace 去重：{before} -> {len(turns)}")

    result = merge_by_session(turns, stats)

    print("=" * 60)
    print(f"有效对话轮次：{len(turns)}")
    print(f"丢弃（sys.query 为空）：{stats['empty_query']}")
    print(f"丢弃（output 无 answer 字段）：{stats['no_answer']}")
    print(f"丢弃（answer 为空）：{stats['empty_answer']}")
    print(f"丢弃（output 不是合法 JSON）：{stats['bad_output_json']}")
    print(f"丢弃（只有一方发言、无交互的会话）：{stats['single_speaker']}")
    print(f"丢弃（缺客服开场白、属于中途片段的会话）：{stats['no_greeting']}")
    print(f"sessionId 缺失、按 traceId 单独成组：{stats['missing_session']}")
    print(f"合并后会话数：{len(result)}，总轮次：{int(result['turn_count'].sum()) if len(result) else 0}")
    print("=" * 60)

    output_path = args.output
    if not output_path:
        input_dir = args.input if os.path.isdir(args.input) else os.path.dirname(os.path.abspath(args.input))
        output_path = os.path.join(input_dir, "langfuse_dialogues_merged.xlsx")
    save_result(result, output_path)

    if args.verify:
        verify_result(df, turns, result, stats, source_traces)

    if not result.empty:
        print("\n第一条会话示例：")
        print(result.iloc[0][DIALOGUE_COLUMN][:1000])


if __name__ == "__main__":
    main(sys.argv[1:])
