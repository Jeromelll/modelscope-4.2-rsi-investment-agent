#!/usr/bin/env bash
# 最终提交包一键复现（课题 4.2）
#
# 流程：
#   1) 拉取公开行情（新浪日线 + 前复权因子）
#   2) 拉取 PIT 财报与公告（东方财富财务摘要 + 巨潮公告清单）
#   3) 单元测试（防前视泄露 / 特征 / 过程评分 / 回测 / 验证门 / PIT 财报口径 / 显著性）
#   4) 规则基线（零 Token，秒级）
#   5) 完整 LLM 实验（本机 Ollama Qwen2.5-0.5B；无 Ollama 则跳过并保留规则基线）
#
# 用法：
#   bash scripts/reproduce.sh                    # 默认 24 只完整池
#   bash scripts/reproduce.sh configs/mvp_pool.json
#   OFFLINE=1 bash scripts/reproduce.sh          # 只用已缓存数据（离线复算）
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${1:-configs/pool.json}"
RUN_SUFFIX="$(basename "${CONFIG%.json}")"
OFFLINE_FLAG=""
if [[ "${OFFLINE:-0}" == "1" ]]; then
  OFFLINE_FLAG="--offline"
fi

echo "==> 配置：${CONFIG}（${RUN_SUFFIX}）"

if [[ -z "${OFFLINE_FLAG}" ]]; then
  echo "==> 1/5 拉取公开行情"
  python3 scripts/fetch_data.py --config "${CONFIG}" || echo "（行情拉取失败，将使用已有缓存）"
  echo "==> 2/5 拉取 PIT 财报与公告"
  python3 scripts/fetch_fundamentals.py --config "${CONFIG}" || echo "（财报/公告拉取失败，将使用已有缓存）"
else
  echo "==> 1/5、2/5 跳过（OFFLINE=1）"
fi

echo "==> 3/5 单元测试"
python3 -m pytest tests/ -q

echo "==> 4/5 纯规则基线（零 Token）"
PYTHONHASHSEED=0 python3 scripts/run_experiment.py \
  --config "${CONFIG}" --mode rule --step 10 --rounds 3 \
  --run-id "repro-rule-${RUN_SUFFIX}" ${OFFLINE_FLAG}

echo "==> 5/5 完整 LLM 实验（本地 Ollama Qwen2.5-0.5B，零 API 费用）"
if curl -s --noproxy '*' --max-time 5 http://127.0.0.1:11434/api/tags | grep -q 'qwen2.5:0.5b'; then
  PYTHONHASHSEED=0 python3 scripts/run_experiment.py \
    --config "${CONFIG}" --mode hybrid --model qwen2.5:0.5b \
    --step 10 --rounds 3 \
    --run-id "repro-qwen05b-${RUN_SUFFIX}" ${OFFLINE_FLAG}
  PYTHONHASHSEED=0 python3 scripts/run_experiment.py \
    --config "${CONFIG}" --mode hybrid --model qwen2.5:0.5b \
    --step 10 --rounds 3 --with-fundamentals \
    --run-id "repro-fund-${RUN_SUFFIX}" ${OFFLINE_FLAG}
else
  echo "未检测到本机 Ollama qwen2.5:0.5b，跳过 LLM 实验（规则基线与单测已完成）。"
fi

echo "完成。产物在 experiments/repro-*-${RUN_SUFFIX}/（REPORT.md、metrics.json、demo.html）。"
