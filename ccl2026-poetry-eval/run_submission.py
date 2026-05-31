"""官方提交文件生成入口。

这是比赛时最推荐运行的脚本。

示例：

1. 只跑每个 task 1 条，并使用 dry-run/mock，不调用真实模型：
   python run_submission.py --limit 1 --dry-run

2. 使用本地 Ollama 环境文件：
   python run_submission.py --env-file ../../deploy/env_qwen35_9b.ps1 --limit 1

3. 正式全量生成：
   python run_submission.py --output outputs/submission_final.json

注意：
- 这个脚本不实现模型调用，模型调用仍然走井盖的 LLMClient。
- 这个脚本只负责加载环境变量、启动 official_pipeline、打印摘要。
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
# WORKSPACE 指向比赛项目根目录：G:\LLMLearningProject\天池大赛
# run_submission.py 在 井盖思路/ccl2026-poetry-eval 下，所以 parents[1] 回到项目根。
WORKSPACE = ROOT.parents[1]


def build_parser() -> argparse.ArgumentParser:
    """定义命令行参数。

    参数尽量和比赛实际操作对应：
    - test-dir: 官方测试集目录
    - output: 最终提交文件路径
    - bad-cases: 调试问题记录路径
    - limit: 调试时只跑前 N 条
    - dry-run: 不调用模型，只测试流程
    - env-file: 运行前加载本地模型环境变量
    - repair-rounds: 每条样本格式修复轮数，内部最少 5 轮
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", default=str(WORKSPACE / "CCPA2026-test_data"))
    parser.add_argument("--train-dir", default=str(WORKSPACE / "CCPA2026-train_data"))
    parser.add_argument("--output", default=str(ROOT / "outputs" / "submission.json"))
    parser.add_argument("--bad-cases", default=str(ROOT / "outputs" / "bad_cases.jsonl"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--env-file", default="", help="Optional .env or PowerShell env script.")
    parser.add_argument("--repair-rounds", type=int, default=5, help="Schema repair rounds per sample; minimum is 5.")
    return parser


def load_env_file(path: str) -> None:
    """读取 .env 或 PowerShell env 脚本。

    为什么这里要自己读 env 文件？
    因为井盖的 config.py 在 import 时会读取 os.getenv。
    所以必须先把 OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL 放进环境变量，
    再 import src.official_pipeline。

    支持两种写法：

    普通 .env:
        OPENAI_BASE_URL=http://127.0.0.1:11434/v1
        OPENAI_API_KEY=ollama
        OPENAI_MODEL=qwen3-vl:4b-instruct

    PowerShell:
        $env:OPENAI_BASE_URL = "http://127.0.0.1:11434/v1"
    """
    if not path:
        return
    env_path = Path(path)
    for line in env_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        # 先尝试解析 PowerShell 的 $env:KEY = "VALUE"。
        match = re.match(r'^\$env:([A-Za-z_][A-Za-z0-9_]*)\s*=\s*["\']?(.*?)["\']?$', text)
        if not match and "=" in text:
            # 如果不是 PowerShell 格式，再尝试普通 KEY=VALUE。
            key, value = text.split("=", 1)
            match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)$", key.strip())
            if match:
                os.environ[match.group(1)] = value.strip().strip('"').strip("'")
            continue
        if match:
            os.environ[match.group(1)] = match.group(2)


def main() -> None:
    args = build_parser().parse_args()
    load_env_file(args.env_file)

    # 重要：必须在 load_env_file 之后再 import。
    # 否则 config.py 会先读取旧环境变量，env-file 就不会生效。
    from src.official_pipeline import run_official_submission

    # run_official_submission 会完成：
    # 1. 读取官方 task1-task4
    # 2. 调用井盖 core pipeline
    # 3. 转官方格式
    # 4. schema 校验 + repair loop
    # 5. 保存 submission 和 bad cases
    result = run_official_submission(
        test_dir=args.test_dir,
        train_dir=args.train_dir,
        output_path=args.output,
        bad_cases_path=args.bad_cases,
        limit=args.limit,
        dry_run=args.dry_run,
        repair_rounds=args.repair_rounds,
    )
    submission = result["submission"]
    # 打印每个 task 的生成条数和 schema 错误，方便命令行快速确认。
    summary = {name: len(rows) for name, rows in submission.items()}
    print(json.dumps({"rows": summary, "errors": result["errors"]}, ensure_ascii=False, indent=2))
    print(f"wrote {args.output}")
    print(f"bad cases {len(result['bad_cases'])}: {args.bad_cases}")


if __name__ == "__main__":
    main()
