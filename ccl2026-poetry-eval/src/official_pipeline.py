"""官方比赛提交流水线。

这个文件是同学 C 负责的外层流程。
井盖的 `pipeline.py` 仍然只负责 Agent 推理；这里负责官方数据、官方格式、
格式修复、bad case 记录和最终提交文件。
"""

from pathlib import Path

from .bad_cases import BadCaseRecorder
from .config import settings
from .llm_client import LLMClient
from .official_data import OfficialAdapters, OfficialDataIO, TASK_NAMES, fallback_row
from .official_schema import OfficialSubmissionValidator
from .pipeline import PoetryEvalPipeline
from .tools import dispatch_sub_task_prompt, enforce_json_schema


class OfficialPipeline:
    # 官方 task 文件名和井盖内部 prompt id 的对应关系。
    TASK_TO_PROMPT = {
        "task1": "1-1",
        "task2": "1-4",
        "task3": "2-1",
        "task4": "2-2",
    }

    def __init__(self, client=None, recorder=None, repair_rounds=5):
        # core 是井盖原来的 Agent 流水线，不在这里重写。
        self.core = PoetryEvalPipeline(settings, client=client)
        # adapters 负责把 Agent 输出转为官方格式，并在 schema 报错时做确定性修复。
        self.adapters = OfficialAdapters()
        # validator 只检查官方格式，不检查答案对错。
        self.validator = OfficialSubmissionValidator()
        # recorder 记录异常、schema 修不好、空答案等问题，方便后续给 A/B 反馈。
        self.recorder = recorder
        if self.recorder is None:
            self.recorder = BadCaseRecorder()

        # 打比赛时不能只修一轮。这里保证至少修 5 轮。
        self.repair_rounds = repair_rounds
        if self.repair_rounds < 5:
            self.repair_rounds = 5

    def run_all(self, test_data, limit=None):
        """依次处理 task1 到 task4，返回官方提交格式的大 dict。"""
        submission = {}
        for task_name in TASK_NAMES:
            rows = test_data[task_name]
            if limit is not None:
                rows = rows[:limit]
            submission[task_name] = self.run_task(task_name, rows)
        return submission

    def run_task(self, task_name, rows):
        """处理某一个 task 文件中的所有样本。"""
        output_rows = []
        index = 0
        for sample in rows:
            output_rows.append(self.run_one_sample(task_name, sample, index))
            index += 1
        return output_rows

    def run_one_sample(self, task_name, sample, index):
        """处理单条样本：模型生成 -> 转官方格式 -> 格式修复闭环。"""
        try:
            # raw_result 是井盖 core pipeline 的输出，通常包含 prediction/reason/evidence。
            raw_result = self.run_core_pipeline(task_name, sample, index)
            # row 是 official adapter 转换后的官方单条提交格式。
            row = self.adapters.adapt(task_name, sample, raw_result)
        except Exception as exc:
            # 这里兜住模型调用、JSON 解析、adapter 异常，避免全量跑批中断。
            self.recorder.record(
                task=task_name,
                idx=sample.get("idx", index),
                error_type=type(exc).__name__,
                message=str(exc),
                sample=sample,
            )
            row = fallback_row(task_name, sample)

        return self.repair_until_valid(task_name, sample, row)

    def run_core_pipeline(self, task_name, sample, index):
        """调用井盖原来的 Agent 流程。

        这里没有修改井盖的 pipeline.py。我们只是在外层明确指定 task id，
        避免官方 task2/task3/task4 被自动识别错。
        """
        prompt_id = self.TASK_TO_PROMPT[task_name]
        task_plan = dispatch_sub_task_prompt(sample, prompt_id)

        # context 会传给 Evoker/Parser/Critic/Umpire。
        # 这里保留最少字段，避免 official layer 掺入太多 Agent 内部逻辑。
        context = {
            "sample_id": str(sample.get("idx", index)),
            "task_plan": task_plan,
            "options": [],
        }

        track = task_plan["track"]
        # 这里调用了 core pipeline 的内部方法，是为了不修改井盖 pipeline.py。
        # 后续如果井盖愿意暴露 run_sample_as(task_id=...) 这种公开接口，
        # 这里可以改成调用公开接口。
        if track == "basic_understanding":
            payload = self.core._run_basic_understanding(sample, task_plan, context)
        elif track == "analogy_reasoning":
            payload = self.core._run_analogy_reasoning(sample, task_plan, context)
        elif track == "critical_analysis":
            payload = self.core._run_critical_analysis(sample, task_plan, context)
        else:
            raise ValueError("Unsupported task track: " + str(track))

        # 这是井盖 tools.py 里的轻量 JSON 字段补齐，不是官方格式校验。
        final_payload = enforce_json_schema(payload, task_plan["output_schema"])
        final_payload["id"] = str(sample.get("idx", index))
        final_payload["task_id"] = task_plan["task_id"]
        return final_payload

    def repair_until_valid(self, task_name, sample, row):
        """根据官方 schema 错误，调用 adapter 做确定性修复。

        只修格式，不修答案质量。比如空字符串是质量问题，不是格式问题。
        """
        errors = self.validator.validate_one(task_name, row, sample)

        round_index = 0
        while errors and round_index < self.repair_rounds:
            # repair 是确定性修复，不调用模型，所以很快。
            # 它主要修字段类型、idx、选项字母、task1 key 这些格式问题。
            row = self.adapters.repair(task_name, sample, row, errors)
            errors = self.validator.validate_one(task_name, row, sample)
            round_index += 1

        if errors:
            # 理论上常见格式问题都能修好。
            # 如果 5 轮后还失败，就必须记录，避免静默生成不可提交文件。
            self.recorder.record(
                task=task_name,
                idx=sample.get("idx", ""),
                error_type="UnrepairedSchema",
                message="; ".join(errors),
                sample=sample,
                raw_output=row,
            )
        return row

    def validate_submission(self, submission, test_data):
        """对完整 submission 做最终官方格式检查。"""
        return self.validator.validate(submission, test_data)

    def record_quality_warnings(self, submission):
        """记录质量问题。

        注意：这些问题不一定导致官方格式失败，但会影响得分。
        """
        for row in submission.get("task1", []):
            words = row.get("ans_qa_words", {})
            sents = row.get("ans_qa_sents", {})
            # 空答案不一定导致官方格式失败，但会影响 BLEU/BERTScore。
            for value in words.values():
                if not str(value).strip():
                    self.recorder.record("task1", row.get("idx"), "EmptyAnswer", "empty word answer")
                    break
            for value in sents.values():
                if not str(value).strip():
                    self.recorder.record("task1", row.get("idx"), "EmptyAnswer", "empty sentence answer")
                    break

        for row in submission.get("task2", []):
            if row.get("flag") == 1 and not str(row.get("answer", "")).strip():
                self.recorder.record("task2", row.get("idx"), "EmptyAnswer", "empty allusion answer")

        for row in submission.get("task3", []):
            # task3 空字符串是最危险的质量问题之一：格式合法，但准确率必然很差。
            for item in row.get("answer", []):
                if not str(item).strip():
                    self.recorder.record("task3", row.get("idx"), "EmptyAnswer", "empty answer item")
                    break


def run_official_submission(
    test_dir,
    output_path,
    train_dir="",
    bad_cases_path="",
    limit=None,
    dry_run=False,
    repair_rounds=5,
):
    """run_submission.py 调用的总入口。"""
    # 读取官方测试集。test_data 是：
    # {"task1": [...], "task2": [...], "task3": [...], "task4": [...]}
    io = OfficialDataIO(train_dir=train_dir, test_dir=test_dir)
    test_data = io.load_all_test()

    # recorder 会贯穿整个运行过程，最后写入 bad_cases_path。
    recorder = BadCaseRecorder(bad_cases_path)
    # 仍然使用井盖写好的 LLMClient。dry_run=True 时不调用真实模型。
    client = LLMClient(settings, dry_run=dry_run)
    pipeline = OfficialPipeline(client=client, recorder=recorder, repair_rounds=repair_rounds)

    # 真正生成 submission。
    submission = pipeline.run_all(test_data, limit=limit)

    # 如果只跑 limit 条，最终检查也只拿前 limit 条官方数据对齐。
    validation_data = test_data
    if limit is not None:
        validation_data = {}
        for task_name in TASK_NAMES:
            validation_data[task_name] = test_data[task_name][:limit]

    errors = pipeline.validate_submission(submission, validation_data)

    # dry-run 是 mock 流程，空答案不算 bad case；真实模型才记录质量 warning。
    if not dry_run:
        pipeline.record_quality_warnings(submission)

    for message in errors:
        recorder.record("schema", "", "ValidationError", message)

    recorder.save()
    io.save_submission(Path(output_path), submission)
    return {"submission": submission, "errors": errors, "bad_cases": recorder.rows}
