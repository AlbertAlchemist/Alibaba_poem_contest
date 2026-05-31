"""Bad case 记录器。

bad case 是给同学 A/B/C 调试用的，不是官方提交内容。

记录内容包括：
- 哪个 task
- 哪个 idx
- 错误类型
- 错误说明
- 原始输入 sample
- 原始模型输出或修复后的 row

文件格式使用 JSONL，一行一个 JSON，后续可以很方便地转成表格。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class BadCaseRecorder:
    """把异常和质量问题记录到内存，最后统一写入 JSONL 文件。"""

    def __init__(self, path: str | Path = "") -> None:
        # path 为空时只在内存里记，不落盘；测试时可以这样用。
        self.path = Path(path) if path else None
        # rows 用于保存本次运行中所有 bad case。
        self.rows: list[dict[str, Any]] = []

    def record(
        self,
        task: str,
        idx: Any,
        error_type: str,
        message: str,
        sample: Any = None,
        raw_output: Any = None,
    ) -> None:
        """新增一条 bad case。

        task:
            task1/task2/task3/task4/schema 等。
        idx:
            官方样本 idx。schema 级别错误可能没有具体 idx。
        error_type:
            例如 EmptyAnswer、ValidationError、UnrepairedSchema、HTTPError。
        message:
            给人看的说明，后面开会分析 bad cases 时主要看这个字段。
        sample:
            原始输入样本，方便复现。
        raw_output:
            模型原始输出或 adapter 修复后的输出，方便定位问题来自哪里。
        """
        self.rows.append(
            {
                "task": task,
                "idx": idx,
                "error_type": error_type,
                "message": message,
                "sample": sample,
                "raw_output": raw_output,
            }
        )

    def save(self) -> None:
        """把内存中的 bad cases 写入 JSONL 文件。"""
        if self.path is None:
            return
        # 确保 outputs/ 这类目录存在。
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as file:
            for row in self.rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
