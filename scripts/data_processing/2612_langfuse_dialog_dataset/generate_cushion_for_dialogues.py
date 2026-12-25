"""读取采样后的对话，滑动窗口切片后逐段调用垫话服务，垫话写入 F 列。

切片规则：
- 上边缘固定在第一句，下边缘逐行下移；
- 每段必须以客户发言结尾（下一句才是待生成的客服垫话）；
- 一通对话切成多段，每段输出为一行，仍放在 E 列；
- F 列为调用垫话服务返回的垫话；
- G 列为该片段后面紧跟的一句话（客服或客户均可，没有则为空），作为垫话生成的参考上下文。

输出：新文件（默认 dialogues_30k_cushion.xlsx），A-E 列保持原样，F 列为"垫话"，G 列为"下一句"。
支持 --resume 断点续跑，每 100 条自动落盘一次。

用法：
    python3 generate_cushion_for_dialogues.py \
        -i dialogues_30k.xlsx \
        -o dialogues_30k_cushion.xlsx \
        --resume
"""

import argparse
import time

import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

DEFAULT_INPUT = ("/data1/xujianjun/workspace_benz_sit/dianhua_sft/2612_langfuse_dialog_dataset/dialogues_30k.xlsx")
DEFAULT_URL = "http://172.16.254.35:5011"
NEXT_COLUMN = "下一句"
CUSHION_COLUMN = "垫话"


def split_segments(dialogue):
    """把一通对话按"以客户发言结尾"切分，返回 (片段, 片段后紧跟的一句)；无下一句时为空串。"""
    lines = [line for line in str(dialogue).split("\n") if line.strip()]
    segments = []
    for i, line in enumerate(lines):
        if line.startswith("客户："):
            next_line = lines[i + 1] if i + 1 < len(lines) else ""
            segments.append((lines[: i + 1], next_line))
    return segments


def call_cushion(session, url, source, session_id, segment, retries=3, timeout=30):
    """调用垫话生成接口，返回垫话文本；失败返回空字符串。"""
    payload = {
        "source": source,
        "session_id": session_id,
        "dialog_history": segment,
    }
    for attempt in range(1, retries + 1):
        try:
            resp = session.post(f"{url.rstrip('/')}/generate", json=payload, timeout=timeout)
            resp.raise_for_status()
            body = resp.json()
            if body.get("code") == 200:
                return str((body.get("data") or {}).get("dianhua") or "").strip()
            print(f"  [接口返回异常] session={session_id} code={body.get('code')} msg={body.get('message')}")
            return ""
        except Exception as exc:
            if attempt == retries:
                print(f"  [调用失败] session={session_id} 第{attempt}次: {str(exc)[:80]}")
                return ""
            time.sleep(attempt)
    return ""


def main(argv=None):
    parser = argparse.ArgumentParser(description="滑动窗口切片并调用垫话服务")
    parser.add_argument("-i", "--input", default=DEFAULT_INPUT, help="输入 xlsx")
    parser.add_argument("-o", "--output", help="输出 xlsx，默认在输入同目录生成 *_cushion.xlsx")
    parser.add_argument("--url", default=DEFAULT_URL, help="垫话服务地址")
    parser.add_argument("--source", default="dialogues_30k", help="请求体中的 source 字段")
    parser.add_argument("--workers", type=int, default=1, help="并发数，默认 1 即串行")
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 通对话，用于小样本验证")
    parser.add_argument("--retries", type=int, default=3, help="单段失败重试次数")
    parser.add_argument("--timeout", type=int, default=30, help="单次请求超时秒数")
    parser.add_argument("--resume", action="store_true", help="断点续跑：复用输出文件中已生成的垫话")
    args = parser.parse_args(argv)

    output = args.output or args.input.replace(".xlsx", "_cushion.xlsx")
    df = pd.read_excel(args.input)
    if args.limit:
        df = df.head(args.limit)

    # 1. 切片：一通对话 → 多行片段，每行附带片段后的一句话
    rows = []
    for _, row in df.iterrows():
        base = {col: row[col] for col in df.columns}
        for segment, next_line in split_segments(row["对话内容"]):
            item = dict(base)
            item["对话内容"] = "\n".join(segment)
            item[NEXT_COLUMN] = next_line
            item[CUSHION_COLUMN] = ""
            rows.append(item)

    if not rows:
        print("没有可处理的对话片段")
        return 1
    print(f"读取 {len(df)} 通对话，切片后共 {len(rows)} 个片段，输出：{output}")

    # 2. 断点续跑：按行序复用已生成的结果（切片是确定性的）
    done = 0
    if args.resume:
        try:
            prev = pd.read_excel(output)
            if len(prev) == len(rows) and CUSHION_COLUMN in prev.columns:
                for i, value in enumerate(prev[CUSHION_COLUMN]):
                    if isinstance(value, str) and value.strip():
                        rows[i][CUSHION_COLUMN] = value.strip()
                        done += 1
                print(f"断点续跑：复用已有垫话 {done} 条")
            else:
                print("输出文件与当前切片不一致，忽略 --resume，重新生成")
        except FileNotFoundError:
            print("未找到已有输出文件，从头开始")

    todo = [i for i, r in enumerate(rows) if not r[CUSHION_COLUMN]]
    print(f"待生成 {len(todo)} 条，并发数 {args.workers}")

    columns = df.columns.tolist() + [CUSHION_COLUMN, NEXT_COLUMN]

    # 3. 逐段调用（默认串行）
    start = time.time()

    def task(idx):
        with requests.Session() as session:
            return idx, call_cushion(
                session, args.url, args.source, rows[idx]["sessionId"],
                rows[idx]["对话内容"].split("\n"), args.retries, args.timeout
            )

    processed = 0
    if args.workers <= 1:
        session = requests.Session()
        for idx in todo:
            rows[idx][CUSHION_COLUMN] = call_cushion(
                session, args.url, args.source, rows[idx]["sessionId"],
                rows[idx]["对话内容"].split("\n"), args.retries, args.timeout
            )
            processed += 1
            if processed % 100 == 0 or processed == len(todo):
                elapsed = time.time() - start
                speed = processed / elapsed if elapsed else 0
                eta = (len(todo) - processed) / speed if speed else 0
                print(f"进度 {processed}/{len(todo)}，已耗时 {elapsed / 60:.1f} 分钟，"
                      f"预计剩余 {eta / 60:.1f} 分钟")
                pd.DataFrame(rows)[columns].to_excel(output, index=False)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(task, idx) for idx in todo]
            for future in as_completed(futures):
                idx, cushion = future.result()
                rows[idx][CUSHION_COLUMN] = cushion
                processed += 1
                if processed % 100 == 0 or processed == len(todo):
                    elapsed = time.time() - start
                    speed = processed / elapsed if elapsed else 0
                    eta = (len(todo) - processed) / speed if speed else 0
                    print(f"进度 {processed}/{len(todo)}，已耗时 {elapsed / 60:.1f} 分钟，"
                          f"预计剩余 {eta / 60:.1f} 分钟")
                    pd.DataFrame(rows)[columns].to_excel(output, index=False)

    # 4. 写出最终结果
    out_df = pd.DataFrame(rows)[columns]
    out_df.to_excel(output, index=False)

    empty = int((out_df[CUSHION_COLUMN].astype(str).str.strip() == "").sum())
    print("=" * 60)
    print(f"完成：{len(out_df)} 个片段，其中空垫话 {empty} 条")
    print(f"已写出：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
