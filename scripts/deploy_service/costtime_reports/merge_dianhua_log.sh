#!/bin/bash
yesterday=$(date -d "1 day ago" +%Y%m%d)

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

log "===== 开始合并 $yesterday 垫话日志 ====="

# 1. 切换到工作目录（解决 crontab 默认在家目录执行的问题）
cd /data1/xujianjun/workspace/dianhua_sft/analyse_log || { log "ERROR: 工作目录不存在"; exit 1; }

# 2. 激活 Python 虚拟环境
. ../venv_sft_py311_v2/bin/activate

# 3. 拉取 36 机器昨天的日志
REMOTE_LOG="./dianhua_flask_${yesterday}_36.log"
log "从 36 拉取日志..."
if scp -P 60028 devops@172.16.254.36:/data1/xujianjun/workspace/dianhua_sft/logs/dianhua_flask_${yesterday}.log "$REMOTE_LOG"; then
    log "36 日志拉取成功，行数: $(wc -l < "$REMOTE_LOG")"
else
    log "WARN: 36 日志拉取失败，仅使用本机数据"
fi

# 4. 合并本机日志 + 36 机器日志
LOCAL_LOG="/data1/xujianjun/workspace/dianhua_sft/logs/dianhua_flask_${yesterday}.log"
MERGE_LOG="/data1/xiaohy/file_8003/file/dianhua_flask_${yesterday}_merge.log"

mkdir -p "$(dirname "$MERGE_LOG")"
> "$MERGE_LOG"

if [ -f "$LOCAL_LOG" ]; then
    grep '"total_latency"' "$LOCAL_LOG" >> "$MERGE_LOG"
    log "本机日志行数: $(wc -l < "$LOCAL_LOG")（已过滤 total_latency）"
else
    log "WARN: 本机日志不存在: $LOCAL_LOG"
fi

if [ -f "$REMOTE_LOG" ]; then
    grep '"total_latency"' "$REMOTE_LOG" >> "$MERGE_LOG"
fi

# 按 request_time 升序排列（request_time 是第 12 个双引号分隔字段，位于 dialog_history 之前，不受内部引号影响）
sort -t'"' -k12,12 "$MERGE_LOG" -o "$MERGE_LOG"
log "合并完成，总行数: $(wc -l < "$MERGE_LOG")"
log "输出文件: $MERGE_LOG"

# 5. 执行 Python 分析脚本
# python3 dianhua_costtime_analyse.py -d ./ -l "dianhua_flask_${yesterday}_merge.log" >> dianhua_costtime.log 2>&1
# cp dianhua_costtime.log /data1/xiaohy/file_8003/file/dianhua_costtime.log

log "===== 合并完成 ====="
