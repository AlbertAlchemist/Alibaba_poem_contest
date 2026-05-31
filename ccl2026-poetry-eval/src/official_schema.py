"""官方提交格式检查。

这个文件只检查“能不能按官方格式提交”，不检查答案是否正确。

例如：
- task4 answer 必须是 A/B/C/D，这是格式问题。
- task3 answer 是 ["", ""]，虽然质量很差，但它仍然是 list，这是质量问题。

质量问题由 official_pipeline.py 里的 record_quality_warnings 记录到 bad cases。
"""

from __future__ import annotations

from typing import Any

from .official_data import TASK_NAMES


class OfficialSubmissionValidator:
    """官方 submission 的格式校验器。

    validate() 检查完整 submission。
    validate_one() 检查单条 row，主要给 repair loop 使用。
    """

    def validate(
        self,
        submission: dict[str, Any],
        test_data: dict[str, list[dict[str, Any]]],
    ) -> list[str]:
        """检查完整 submission。

        返回值是错误字符串列表：
        - [] 表示格式通过。
        - 非空表示有格式错误，pipeline 会把它们写进 bad cases。
        """
        errors: list[str] = []
        # 顶层必须正好是 task1/task2/task3/task4，不能少，也不能多。
        if set(submission) != set(TASK_NAMES):
            errors.append("Top-level keys must be task1, task2, task3, task4.")
            return errors
        for task_name in TASK_NAMES:
            rows = submission.get(task_name)
            source = test_data.get(task_name, [])
            # 每个 task 的值必须是 list，因为官方要求 task1/task2/task3/task4 都是数组。
            if not isinstance(rows, list):
                errors.append(f"{task_name} must be a list.")
                continue
            # 生成条数必须和测试集条数一致。否则官方评测会漏样本或多样本。
            if len(rows) != len(source):
                errors.append(f"{task_name} length mismatch: {len(rows)} != {len(source)}.")
            source_by_idx: dict[int, dict[str, Any]] = {}
            for item in source:
                # 用 idx 建索引，后面逐条检查输出 row 是否能对应回官方输入。
                try:
                    source_by_idx[int(item["idx"])] = item
                except (KeyError, TypeError, ValueError):
                    errors.append(f"{task_name} source row has invalid idx.")
            for row in rows:
                self._validate_row(task_name, row, source_by_idx, errors)
        return errors

    def validate_one(self, task_name: str, row: Any, source: dict[str, Any]) -> list[str]:
        """检查单条输出。

        repair loop 会不断调用它：
        row -> validate_one -> errors -> adapter.repair -> validate_one
        """
        errors: list[str] = []
        source_by_idx: dict[int, dict[str, Any]] = {}
        try:
            source_by_idx[int(source["idx"])] = source
        except (KeyError, TypeError, ValueError):
            errors.append(f"{task_name} source row has invalid idx.")
            return errors
        self._validate_row(task_name, row, source_by_idx, errors)
        return errors

    def _validate_row(
        self,
        task_name: str,
        row: Any,
        source_by_idx: dict[int, dict[str, Any]],
        errors: list[str],
    ) -> None:
        # 所有官方输出行都必须是 object，并且必须有 idx。
        if not isinstance(row, dict) or "idx" not in row:
            errors.append(f"{task_name} row must be an object with idx.")
            return
        # idx 必须能转成整数。字符串 "0" 可以接受，"abc" 不行。
        try:
            idx = int(row["idx"])
        except (TypeError, ValueError):
            errors.append(f"{task_name} row has invalid idx: {row.get('idx')}.")
            return
        # 输出 idx 必须能在官方输入中找到。否则说明输出行错位。
        source = source_by_idx.get(idx)
        if source is None:
            errors.append(f"{task_name} idx {idx} is not in source data.")
            return
        if task_name == "task1":
            self._task1(row, source, errors)
        elif task_name == "task2":
            self._task2(row, errors)
        elif task_name == "task3":
            self._task3(row, errors)
        elif task_name == "task4":
            self._task4(row, errors)

    def _task1(self, row: dict[str, Any], source: dict[str, Any], errors: list[str]) -> None:
        """检查 task1：词义、句意、情感选择。"""
        words = row.get("ans_qa_words", {})
        sents = row.get("ans_qa_sents", {})
        # ans_qa_words/ans_qa_sents 必须是对象，不能是字符串或列表。
        if not isinstance(words, dict):
            errors.append(f"task1 idx {row['idx']} ans_qa_words must be object.")
            words = {}
        if not isinstance(sents, dict):
            errors.append(f"task1 idx {row['idx']} ans_qa_sents must be object.")
            sents = {}
        # key 必须和官方输入完全一致。模型不能改写词语，也不能多答/漏答。
        if set(words) != set(source.get("qa_words", [])):
            errors.append(f"task1 idx {row['idx']} word keys mismatch.")
        if set(sents) != set(source.get("qa_sents", [])):
            errors.append(f"task1 idx {row['idx']} sentence keys mismatch.")
        # 情感选择只能是 A/B/C/D。
        if row.get("choose_id") not in {"A", "B", "C", "D"}:
            errors.append(f"task1 idx {row['idx']} invalid choose_id.")

    def _task2(self, row: dict[str, Any], errors: list[str]) -> None:
        """检查 task2：典故 flag 和解释。"""
        # flag 必须是数字 0/1。字符串 "1" 这里不接受，adapter/repair 会负责转成 int。
        if row.get("flag") not in {0, 1}:
            errors.append(f"task2 idx {row['idx']} invalid flag.")
        # answer 必须是字符串；flag=0 时空字符串也合法。
        if not isinstance(row.get("answer"), str):
            errors.append(f"task2 idx {row['idx']} answer must be string.")

    def _task3(self, row: dict[str, Any], errors: list[str]) -> None:
        """检查 task3：填空答案列表。"""
        # 官方要求 answer 是数组。数组内容是否为空属于质量问题，不在 schema 层判。
        if not isinstance(row.get("answer"), list):
            errors.append(f"task3 idx {row['idx']} answer must be list.")

    def _task4(self, row: dict[str, Any], errors: list[str]) -> None:
        """检查 task4：选择题答案。"""
        if row.get("answer") not in {"A", "B", "C", "D"}:
            errors.append(f"task4 idx {row['idx']} invalid answer.")
