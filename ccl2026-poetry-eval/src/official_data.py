"""官方数据读写与结果格式适配。

这个文件是同学 C 的“数据层 + 适配层”。

它解决两个问题：

1. 官方数据怎么读、最终 submission 怎么保存。
   官方数据不是一个大文件，而是 task1.json 到 task4.json 四个文件；
   最终提交又必须合并成一个顶层包含 task1/task2/task3/task4 的 JSON。

2. Agent/Umpire 的输出怎么变成官方提交格式。
   井盖的 Agent 可能返回 prediction/reason/evidence，也可能直接返回官方字段。
   这里负责尽量把各种可能的输出规范化成官方要求字段。

注意：
- 本文件不调用模型。
- 本文件不判断答案对不对。
- 本文件只负责“字段怎么摆放、格式怎么兜底”。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


TASK_NAMES = ("task1", "task2", "task3", "task4")


class OfficialDataIO:
    """官方 JSON 文件读写工具。

    这个类只做很薄的一层封装，避免 pipeline 里到处写 open/json.load/json.dump。
    """

    def __init__(self, train_dir: str | Path = "", test_dir: str | Path = "") -> None:
        # train_dir/test_dir 可以从命令行传入；如果为空，就先放一个空 Path。
        # 真正读取时 load_task 会把 directory 和 task_name 拼成 task1.json 等路径。
        self.train_dir = Path(train_dir) if train_dir else Path()
        self.test_dir = Path(test_dir) if test_dir else Path()

    def load_task(self, directory: str | Path, task_name: str) -> list[dict[str, Any]]:
        """读取某一个官方任务文件，例如 CCPA2026-test_data/task1.json。"""
        path = Path(directory) / f"{task_name}.json"
        # utf-8-sig 可以兼容带 BOM 的 JSON 文件，避免 Windows 环境下读取失败。
        with path.open("r", encoding="utf-8-sig") as file:
            data = json.load(file)
        # 官方每个 task 文件都应该是 JSON array。不是 list 就直接报错。
        if not isinstance(data, list):
            raise TypeError(f"{path} must contain a JSON array.")
        return data

    def load_all_test(self) -> dict[str, list[dict[str, Any]]]:
        """一次性读取 task1-task4 测试集。"""
        return {name: self.load_task(self.test_dir, name) for name in TASK_NAMES}

    def load_all_train(self) -> dict[str, list[dict[str, Any]]]:
        """一次性读取 task1-task4 训练集。现在主要留给以后做本地验证用。"""
        return {name: self.load_task(self.train_dir, name) for name in TASK_NAMES}

    def save_submission(self, output_path: str | Path, submission: dict[str, Any]) -> None:
        """保存最终 submission.json。

        ensure_ascii=False 是为了保留中文，不把古诗词内容转成 \\uXXXX。
        indent=2 是为了人能直接打开检查。
        """
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump(submission, file, ensure_ascii=False, indent=2)
            file.write("\n")


class OfficialAdapters:
    """把 Agent 输出转成官方单条 row 格式。

    设计原则：
    - 如果 Agent 已经返回官方字段，就尽量直接使用。
    - 如果 Agent 只返回 prediction/answer/reason，就做保守兜底。
    - 不在这里“猜正确答案”，只做格式归一。
    """

    def adapt(self, task_name: str, sample: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        """统一入口：根据 task_name 调用对应 adapter。"""
        if task_name == "task1":
            return self.adapt_task1(sample, result)
        if task_name == "task2":
            return self.adapt_task2(sample, result)
        if task_name == "task3":
            return self.adapt_task3(sample, result)
        if task_name == "task4":
            return self.adapt_task4(sample, result)
        raise ValueError(f"Unknown task: {task_name}")

    def adapt_task1(self, sample: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        """适配 task1：字词理解 + 诗句理解 + 情感选择。

        官方要求：
        - ans_qa_words 的 key 必须和输入 qa_words 完全一致。
        - ans_qa_sents 的 key 必须和输入 qa_sents 完全一致。
        - choose_id 必须是 A/B/C/D。

        如果模型没有给某个词/句的单独答案，就用 prediction/reason 等主文本兜底。
        这样至少能保证字段完整，后续 schema 不会因为 key 缺失失败。
        """
        words = sample.get("qa_words", [])
        sents = sample.get("qa_sents", [])
        raw_words = _as_dict(result.get("ans_qa_words"))
        raw_sents = _as_dict(result.get("ans_qa_sents"))
        text = _main_text(result)
        return {
            "idx": int(sample["idx"]),
            "ans_qa_words": {word: str(raw_words.get(word) or text) for word in words},
            "ans_qa_sents": {sent: str(raw_sents.get(sent) or text) for sent in sents},
            "choose_id": _choice_from_sample(sample, result.get("choose_id") or result.get("prediction"), "A"),
        }

    def adapt_task2(self, sample: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        """适配 task2：典故识别。

        官方要求：
        - flag=1 表示有典故，此时 answer 应该写解释。
        - flag=0 表示无典故，此时 answer 可以为空。

        如果模型没有显式给 flag，就根据文本里是否出现“无典故/未用典”等表达保守判断。
        """
        flag = result.get("flag")
        text = _main_text(result)
        if flag not in (0, 1, "0", "1"):
            flag = 0 if _means_no_allusion(text) else 1 if text else 0
        answer = "" if int(flag) == 0 else str(result.get("answer") or text)
        return {
            "idx": int(sample["idx"]),
            "flag": int(flag),
            "answer": answer,
        }

    def adapt_task3(self, sample: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        """适配 task3：古诗文填空/类比推理。

        官方要求 answer 是 list[str]。
        题干里有几个 __________，一般就应该返回几个答案。

        注意：这里会用空字符串补齐数量，但这只是为了格式合法。
        空答案会被 official_pipeline 记录为质量 bad case。
        """
        answer = result.get("answer") or result.get("prediction") or []
        if isinstance(answer, str):
            answer = _split_answer(answer)
        if not isinstance(answer, list):
            answer = [str(answer)]
        need = max(1, len(re.findall(r"_{4,}", str(sample.get("que", "")))))
        clean = [str(item).strip() for item in answer if str(item).strip()]
        while len(clean) < need:
            clean.append("")
        return {"idx": int(sample["idx"]), "answer": clean[:need]}

    def adapt_task4(self, sample: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        """适配 task4：诗词辨析选择题。

        官方只需要 answer 是 A/B/C/D。
        如果模型输出“答案：C”“选C项”，_choice 会尝试解析出 C。
        """
        return {
            "idx": int(sample["idx"]),
            "answer": _choice(result.get("answer") or result.get("prediction"), "A"),
        }

    def repair(
        self,
        task_name: str,
        sample: dict[str, Any],
        row: Any,
        errors: list[str] | None = None,
    ) -> dict[str, Any]:
        """根据 schema 错误做确定性格式修复。

        repair 不调用模型，只根据官方 sample 和已有 row 重新拼官方字段。
        errors 参数暂时不逐条解析；保留它是为了以后可以做更精细的修复策略。
        """
        data = row if isinstance(row, dict) else {}
        if task_name == "task1":
            return self._repair_task1(sample, data)
        if task_name == "task2":
            return self._repair_task2(sample, data)
        if task_name == "task3":
            return self._repair_task3(sample, data)
        if task_name == "task4":
            return self._repair_task4(sample, data)
        raise ValueError(f"Unknown task: {task_name}")

    def _repair_task1(self, sample: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
        # 重新按 sample 的 qa_words/qa_sents 建 key，直接消除“缺 key/多 key/key 改写”问题。
        words = _as_dict(row.get("ans_qa_words"))
        sents = _as_dict(row.get("ans_qa_sents"))
        text = _main_text(row)
        return {
            "idx": _sample_idx(sample),
            "ans_qa_words": {word: str(words.get(word) or text) for word in sample.get("qa_words", [])},
            "ans_qa_sents": {sent: str(sents.get(sent) or text) for sent in sample.get("qa_sents", [])},
            "choose_id": _choice_from_sample(sample, row.get("choose_id") or row.get("answer") or row.get("prediction"), "A"),
        }

    def _repair_task2(self, sample: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
        # flag 非 0/1 时，根据 answer 文本兜底判断；flag=0 时强制 answer 为空。
        answer = str(row.get("answer") or row.get("prediction") or "")
        flag = row.get("flag")
        if flag not in (0, 1, "0", "1"):
            flag = 0 if _means_no_allusion(answer) else 1 if answer else 0
        flag = int(flag)
        return {"idx": _sample_idx(sample), "flag": flag, "answer": "" if flag == 0 else answer}

    def _repair_task3(self, sample: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
        # answer 不是 list 时转成 list；数量不足时补空字符串，保证官方格式合法。
        answer = row.get("answer") or row.get("prediction") or []
        if isinstance(answer, str):
            answer = _split_answer(answer)
        if not isinstance(answer, list):
            answer = [str(answer)]
        need = max(1, len(re.findall(r"_{4,}", str(sample.get("que", "")))))
        fixed = [str(item).strip() for item in answer]
        while len(fixed) < need:
            fixed.append("")
        return {"idx": _sample_idx(sample), "answer": fixed[:need]}

    def _repair_task4(self, sample: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
        # 重新解析 A/B/C/D，仍解析不到就默认 A，避免格式失败。
        value = row.get("answer") or row.get("prediction")
        return {"idx": _sample_idx(sample), "answer": _choice(value, "A")}


def fallback_row(task_name: str, sample: dict[str, Any]) -> dict[str, Any]:
    """异常兜底行。

    如果模型调用或 adapter 出异常，pipeline 不能直接崩。
    这里生成一个最小合法行，然后交给 repair/schema 继续处理。
    """
    return OfficialAdapters().adapt(task_name, sample, {})


def _sample_idx(sample: dict[str, Any]) -> int:
    """从官方 sample 里拿 idx。官方测试集每条都有 idx。"""
    return int(sample.get("idx", 0))


def _as_dict(value: Any) -> dict[str, Any]:
    """只有 dict 才当作 dict 用，其他类型统一视为空 dict。"""
    return value if isinstance(value, dict) else {}


def _main_text(result: dict[str, Any]) -> str:
    """从模型结果里找一段最可能代表“主答案”的文本。

    不同 Agent 可能返回 prediction/answer/output/reason 等不同字段；
    adapter 需要一个统一兜底文本。
    """
    for key in (
        "prediction",
        "answer",
        "output",
        "reason",
        "revised_prediction",
        "candidate_prediction",
        "explanation",
    ):
        value = result.get(key)
        if value:
            return str(value).strip()
    return ""


def _choice(value: Any, default: str) -> str:
    """从文本里解析 A/B/C/D。

    只接受明确写法，例如：
    - "A"
    - "答案：C"
    - "选D项"

    不从任意英文单词里随便抓 A/B/C/D，避免把 DRY_RUN 误判成 D。
    """
    text = str(value or "").strip().upper()
    if text in {"A", "B", "C", "D"}:
        return text
    match = re.search(r"(?:答案|选项|选择|选|ANSWER|OPTION|CHOOSE_ID|CHOOSE)\s*[:：]?\s*([ABCD])\s*(?:项)?", text)
    return match.group(1) if match else default


def _choice_from_sample(sample: dict[str, Any], value: Any, default: str) -> str:
    """task1 情感题专用选项解析。

    有些模型不会输出 A/B/C/D，而是输出“惜别的感伤”这种中文情感。
    官方输入里有 choose 字典，所以这里会尝试把中文情感映射回选项字母。
    """
    choice = _choice(value, "")
    if choice:
        return choice
    text = str(value or "")
    options = sample.get("choose", {})
    if isinstance(options, dict):
        for key, option_text in options.items():
            if str(option_text) and str(option_text) in text:
                return str(key)
        best_key = ""
        best_score = 0
        for key, option_text in options.items():
            score = _overlap_score(text, str(option_text))
            if score > best_score:
                best_key = str(key)
                best_score = score
        if best_score >= 2:
            return best_key
    return default


def _means_no_allusion(text: str) -> bool:
    """判断模型是否表达了“无典故”。

    这个函数只用于 flag 缺失时的兜底。它不是语义判断器，只看常见表达。
    """
    if text.strip() in {"无", "没有", "未见"}:
        return True
    return any(
        word in text
        for word in ("无典故", "没有典故", "不含典故", "未见典故", "无明显典故", "没有用典", "未用典", "无出处")
    )


def _overlap_score(left: str, right: str) -> int:
    """计算两个中文短语的简单字面重叠分。

    用在 task1 情感映射中，例如模型输出“感伤”，选项是“惜别的感伤”。
    """
    useful = set(ch for ch in right if "\u4e00" <= ch <= "\u9fff")
    return sum(1 for ch in useful if ch in left)


def _split_answer(text: str) -> list[str]:
    """把模型输出的填空答案拆成 list。

    优先尝试 JSON 解析；如果不是 JSON，就按常见中文/英文分隔符切分。
    """
    stripped = text.strip()
    if not stripped:
        return []
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return [part.strip() for part in re.split(r"[，,；;、\n]", stripped) if part.strip()]
    if isinstance(parsed, list):
        return [str(item) for item in parsed]
    if isinstance(parsed, dict):
        value = parsed.get("answer") or parsed.get("prediction") or []
        return value if isinstance(value, list) else [str(value)]
    return [str(parsed)]
