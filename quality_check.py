import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd


def load_rules(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_text(text: str) -> str:
    return "".join(str(text or "").split())


def load_transcript(path: Path) -> dict:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        text = data.get("text", "")
        call_id = data.get("call_id") or path.stem
        segments = data.get("segments") or []
        return {
            "call_id": call_id,
            "text": normalize_text(text),
            "segments": segments,
            "source": str(path),
        }
    text = path.read_text(encoding="utf-8")
    return {"call_id": path.stem, "text": normalize_text(text), "segments": [], "source": str(path)}


def scoped_text(text: str, rule: dict) -> Tuple[str, int]:
    scope = rule.get("scope", "all")
    window = int(rule.get("window_chars", 0) or 0)
    if scope == "start" and window:
        return text[:window], 0
    if scope == "end" and window:
        start = max(0, len(text) - window)
        return text[start:], start
    return text, 0


def find_hits(text: str, keywords: List[str]) -> List[str]:
    return [keyword for keyword in keywords if keyword and keyword in text]


def fmt_time(seconds: Any) -> str:
    try:
        seconds = max(0, float(seconds))
    except Exception:
        return ""
    minute = int(seconds // 60)
    second = int(seconds % 60)
    return f"{minute:02d}:{second:02d}"


def segment_evidence(segments: List[dict], keywords: List[str], fallback_text: str) -> str:
    if not keywords:
        return ""
    for segment in segments:
        text = normalize_text(segment.get("text", ""))
        matched = [keyword for keyword in keywords if keyword in text]
        if matched:
            start = fmt_time(segment.get("start", 0))
            end = fmt_time(segment.get("end", 0))
            return f"{start}-{end} 命中[{','.join(matched)}]：{text[:120]}"
    return f"全文命中[{','.join(keywords)}]：{fallback_text[:120]}"


def evaluate_rule(transcript: dict, rule: dict, score_per_rule: int) -> dict:
    full_text = transcript["text"]
    body, offset = scoped_text(full_text, rule)
    rule_type = rule["type"]
    hits = find_hits(body, rule.get("keywords", []))
    condition_hits = find_hits(full_text, rule.get("condition_keywords", []))

    if rule_type == "required_any":
        passed = bool(hits)
        reason = "命中关键词：" + "、".join(hits) if passed else "未命中要求关键词"
        score = score_per_rule if passed else 0
    elif rule_type == "forbidden_any":
        passed = not hits
        reason = "未出现禁用话术" if passed else "出现禁用话术：" + "、".join(hits)
        score = score_per_rule if passed else 0
    elif rule_type == "conditional_required_any":
        if not condition_hits:
            passed = True
            reason = "未识别到客户投诉场景"
            score = score_per_rule
        else:
            passed = bool(hits)
            reason = (
                "投诉场景命中："
                + "、".join(condition_hits)
                + ("；安抚命中：" + "、".join(hits) if hits else "；未命中安抚话术")
            )
            score = score_per_rule if passed else 0
    else:
        raise ValueError(f"Unsupported rule type: {rule_type}")

    evidence_hits = hits or condition_hits
    evidence = segment_evidence(transcript.get("segments") or [], evidence_hits, body)
    if not evidence and not passed:
        scoped_label = rule.get("scope", "all")
        evidence = f"{scoped_label}范围未命中；检查起始字符={offset}"

    return {
        "rule_id": rule["id"],
        "rule_name": rule["name"],
        "passed": passed,
        "score": score,
        "deduction": score_per_rule - score,
        "reason": reason,
        "hits": "、".join(hits),
        "condition_hits": "、".join(condition_hits),
        "evidence": evidence,
    }


def evaluate_transcript(transcript: dict, rules_config: dict) -> Tuple[dict, List[dict]]:
    score_per_rule = int(rules_config.get("score_per_rule", 20))
    detail_rows = []
    total = 0
    failed = []

    for rule in rules_config["rules"]:
        result = evaluate_rule(transcript, rule, score_per_rule)
        total += result["score"]
        if not result["passed"]:
            failed.append(result["rule_name"])
        detail_rows.append(
            {
                "call_id": transcript["call_id"],
                "rule_id": result["rule_id"],
                "rule_name": result["rule_name"],
                "passed": result["passed"],
                "score": result["score"],
                "deduction": result["deduction"],
                "reason": result["reason"],
                "hits": result["hits"],
                "condition_hits": result["condition_hits"],
                "evidence": result["evidence"],
                "source": transcript["source"],
            }
        )

    summary = {
        "call_id": transcript["call_id"],
        "score": total,
        "passed": not failed,
        "failed_rules": "；".join(failed),
        "text_length": len(transcript["text"]),
        "source": transcript["source"],
    }
    return summary, detail_rows


def detail_text(details: List[dict]) -> str:
    failed = [row for row in details if not row["passed"]]
    if not failed:
        return "无扣分行为"
    return "\n".join(
        f"{row['rule_name']}：{row['reason']}，扣 {row['deduction']} 分；证据：{row['evidence']}"
        for row in failed
    )


def iter_transcript_files(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    files = sorted(
        p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".json"}
    )
    by_stem = {}
    for file_path in files:
        key = str(file_path.with_suffix(""))
        existing = by_stem.get(key)
        if existing is None or file_path.suffix.lower() == ".json":
            by_stem[key] = file_path
    return sorted(by_stem.values())


def summary_to_cn(row: dict) -> dict:
    return {
        "呼叫ID": row["call_id"],
        "总分": row["score"],
        "是否通过": "通过" if row["passed"] else "不通过",
        "不通过规则": row["failed_rules"],
        "文本长度": row["text_length"],
        "文本来源": row["source"],
    }


def detail_to_cn(row: dict) -> dict:
    return {
        "呼叫ID": row["call_id"],
        "规则ID": row["rule_id"],
        "规则名称": row["rule_name"],
        "是否通过": "通过" if row["passed"] else "不通过",
        "得分": row["score"],
        "扣分": row["deduction"],
        "原因": row["reason"],
        "命中词": row["hits"],
        "条件命中词": row["condition_hits"],
        "证据时间片段": row["evidence"],
        "文本来源": row["source"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run after-sales call quality checks on transcripts.")
    parser.add_argument("--transcripts", required=True, help="Transcript file or directory.")
    parser.add_argument("--rules", default="qc_rules.json", help="Rules JSON file.")
    parser.add_argument("--output", default="quality_report.xlsx", help="Output Excel path.")
    args = parser.parse_args()

    rules_config = load_rules(Path(args.rules))
    transcript_files = iter_transcript_files(Path(args.transcripts))
    if not transcript_files:
        raise SystemExit("No transcript .txt or .json files found.")

    summaries = []
    details = []
    for file_path in transcript_files:
        transcript = load_transcript(file_path)
        summary, detail_rows = evaluate_transcript(transcript, rules_config)
        summaries.append(summary_to_cn(summary))
        details.extend(detail_to_cn(row) for row in detail_rows)

    output = Path(args.output)
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame(summaries).to_excel(writer, index=False, sheet_name="汇总")
        pd.DataFrame(details).to_excel(writer, index=False, sheet_name="明细")

    print(f"[OK] {output} ({len(summaries)} transcripts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
