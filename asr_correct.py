#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""WAV 语音转文字，并用 OpenAI-compatible LLM 纠错和分析。

用法：
    $env:ASSEMBLYAI_API_KEY = "your-key"
    python asr_correct.py "C:\path\to\file.wav"

AssemblyAI Key 读取顺序：
    1. 环境变量 ASSEMBLYAI_API_KEY
    2. config.json 中的 assemblyai_api_key

LLM 沿用 config.json / WECHAT_AGENT_* 中现有的聊天智能体配置。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import wave
from pathlib import Path
from typing import Any
from pypinyin import Style, lazy_pinyin

import httpx

from app.config import load_config
from app.core.agent import AgentError, complete_chat, settings_from_config


ASSEMBLYAI_API_BASE = "https://api.assemblyai.com"
DEFAULT_LANGUAGE = "zh"
DEFAULT_WAIT_SECONDS = 180.0
LOW_WORD_CONFIDENCE = 0.65


class AsrError(RuntimeError):
    """可直接展示给用户的转写错误。"""


def _configure_stdio() -> None:
    """Windows 控制台默认可能使用 GBK；统一输出 UTF-8，避免中文乱码。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (LookupError, ValueError):
                pass


def inspect_wav(path: Path) -> dict[str, Any]:
    """读取并校验 WAV 基本信息。"""
    try:
        with wave.open(str(path), "rb") as wav:
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            sample_rate = wav.getframerate()
            frames = wav.getnframes()
    except (wave.Error, EOFError) as exc:
        raise AsrError(f"不是有效的 WAV 文件：{exc}") from exc

    duration = frames / sample_rate if sample_rate else 0.0
    if frames <= 0 or duration <= 0:
        raise AsrError("WAV 文件没有有效音频帧")
    return {
        "channels": channels,
        "sample_width": sample_width,
        "sample_rate": sample_rate,
        "frames": frames,
        "duration_seconds": round(duration, 3),
        "size_bytes": path.stat().st_size,
    }


def _error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
        return json.dumps(body, ensure_ascii=False)[:2000]
    except ValueError:
        return response.text[:2000]


def _checked(response: httpx.Response, action: str) -> httpx.Response:
    if response.is_error:
        raise AsrError(
            f"{action}失败（HTTP {response.status_code}）：{_error_detail(response)}"
        )
    return response


def transcribe_wav(
    path: Path,
    api_key: str,
    language: str = DEFAULT_LANGUAGE,
    wait_seconds: float = DEFAULT_WAIT_SECONDS,
) -> dict[str, Any]:
    """上传 WAV，提交异步转写任务并轮询到完成。"""
    headers = {"authorization": api_key}
    started = time.monotonic()

    with httpx.Client(timeout=90.0, follow_redirects=True) as client:
        # Pre-recorded API 支持常见音频格式；这里以原始二进制上传，避免被当成表单。
        with path.open("rb") as audio:
            upload = client.post(
                f"{ASSEMBLYAI_API_BASE}/v2/upload",
                headers=headers,
                content=audio,
            )
        _checked(upload, "上传音频")
        upload_url = str(upload.json().get("upload_url") or "")
        if not upload_url:
            raise AsrError("上传音频成功，但响应中没有 upload_url")

        submit = client.post(
            f"{ASSEMBLYAI_API_BASE}/v2/transcript",
            headers={**headers, "content-type": "application/json"},
            json={
                "audio_url": upload_url,
                "language_code": language,
            },
        )
        _checked(submit, "提交转写任务")
        transcript_id = str(submit.json().get("id") or "")
        if not transcript_id:
            raise AsrError("提交转写任务成功，但响应中没有任务 ID")

        deadline = started + max(10.0, wait_seconds)
        poll_interval = 1.0
        while time.monotonic() < deadline:
            poll = client.get(
                f"{ASSEMBLYAI_API_BASE}/v2/transcript/{transcript_id}",
                headers=headers,
            )
            _checked(poll, "读取转写结果")
            data = poll.json()
            status = str(data.get("status") or "")

            if status == "completed":
                text = str(data.get("text") or "").strip()
                if not text:
                    raise AsrError("转写已完成，但返回文字为空；请检查录音是否无声")
                data["_wall_time_seconds"] = round(time.monotonic() - started, 3)
                return data

            if status == "error":
                raise AsrError(f"转写失败：{data.get('error') or '未知错误'}")

            time.sleep(poll_interval)
            poll_interval = min(poll_interval * 1.5, 4.0)

    raise AsrError(f"等待转写结果超过 {wait_seconds:.0f} 秒")


def _pinyin_hint(text: str) -> str:
    """把中文字符转换成无调拼音，供 LLM 判断近似口音。"""
    compact = str(text or "").strip()
    if not compact:
        return ""
    return " ".join(
        str(item) for item in lazy_pinyin(compact, style=Style.NORMAL)
        if str(item).strip()
    )


def _format_word_hints(
    transcript: dict[str, Any],
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """生成词级置信度、低置信词和需要做近似音判断的上下文区域。"""
    words = transcript.get("words")
    if not isinstance(words, list):
        return "无词级数据", [], []

    rows: list[dict[str, Any]] = []
    rendered: list[str] = []
    low_indices: list[int] = []
    for word in words:
        if not isinstance(word, dict):
            continue
        text = str(word.get("text") or "")
        try:
            confidence = float(word.get("confidence"))
        except (TypeError, ValueError):
            confidence = 0.0
        pinyin = _pinyin_hint(text)
        rows.append({
            "text": text,
            "pinyin": pinyin,
            "confidence": confidence,
            "start_ms": word.get("start"),
            "end_ms": word.get("end"),
        })
        rendered.append(f"{text}[{pinyin or '?'}]({confidence:.2f})")
        if confidence < LOW_WORD_CONFIDENCE:
            low_indices.append(len(rows) - 1)

    low_confidence = [
        {
            "text": rows[index]["text"],
            "pinyin": rows[index]["pinyin"],
            "confidence": round(rows[index]["confidence"], 4),
            "start_ms": rows[index]["start_ms"],
            "end_ms": rows[index]["end_ms"],
        }
        for index in low_indices
    ]

    phonetic_zones: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for index in low_indices:
        text = rows[index]["text"]
        focus_start = index
        focus_end = index + 1
        while focus_start > 0 and rows[focus_start - 1]["text"] == text:
            focus_start -= 1
        while focus_end < len(rows) and rows[focus_end]["text"] == text:
            focus_end += 1

        context_start = max(0, focus_start - 1)
        context_end = min(len(rows), focus_end + 1)
        key = (focus_start, focus_end)
        if key in seen:
            continue
        seen.add(key)

        focus_text = "".join(row["text"] for row in rows[focus_start:focus_end])
        context_rows = rows[context_start:context_end]
        phonetic_zones.append({
            "focus_text": focus_text,
            "focus_pinyin": _pinyin_hint(focus_text),
            "context_text": "".join(row["text"] for row in context_rows),
            "context_pinyin": " ".join(
                row["pinyin"] for row in context_rows if row["pinyin"]
            ),
            "low_confidence_tokens": [
                {
                    "text": rows[i]["text"],
                    "pinyin": rows[i]["pinyin"],
                    "confidence": round(rows[i]["confidence"], 4),
                }
                for i in low_indices
                if focus_start <= i < focus_end
            ],
        })

    return " ".join(rendered) or "无词级数据", low_confidence, phonetic_zones


def correct_with_llm(transcript: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """结合 ASR 置信度、拼音和上下文，让 LLM 判断近似口音误识别。"""
    settings = settings_from_config(cfg)
    if not settings.base_url or not settings.model:
        raise AgentError("LLM 尚未配置，请检查 config.json 中的 agent_llm_base_url 和 agent_llm_model")

    raw_text = str(transcript.get("text") or "").strip()
    confidence = transcript.get("confidence")
    word_hints, low_words, phonetic_zones = _format_word_hints(transcript)

    system_prompt = """你是严谨的中文语音识别校对助手。你无法直接听到录音，只能看到 ASR 文字、词级置信度、拼音和上下文，因此你的任何替换都只能是“有依据的近似音候选”，不能假装自己真实听懂了发音。
请遵守：
1. 优先检查低置信度词、语义突然不通的片段，以及重复出现的异常词序列。
2. 考虑常见口音和近音混淆，例如：sh/s、zh/z、ch/c、n/l、h/f、an/ang、in/ing、前后鼻音、声调差异，以及声母或韵母局部相近。
3. 替换时比较“原文与候选哪个更合理”，不要求候选完美无缺。候选应发音接近、放入上下文后明显比原文更连贯，并且不增加原文没有的人物、事实或因果关系。若两者都只是勉强成立，则保留原文并列入 uncertainties。
4. 对重复序列必须整体判断，不能只看其中一个字。它可能是真实口吃、强调或连续动作，也可能是整段近音误识别。若原词在上下文中明显不合理，而近音候选能形成更通顺的口语句，可判为 replace，不必因标点或口语省略而拒绝。
5. 保留原话含义、语气和口语风格，不要借纠错之名进行润色或扩写。
6. 分析核心含义时，明确区分原文明确表达与推测。
7. 只输出一个 JSON 对象，不要 Markdown 代码块，不要额外说明。JSON 格式必须为：
{
  "corrected_text": "纠错后的完整文字",
  "meaning": "对核心含义和意图的分析",
  "uncertainties": ["仍无法确定的词或语义，每项一句话"],
  "phonetic_candidates": [
    {
      "original": "需要判断的原始片段",
      "pinyin": "原始片段拼音",
      "candidates": [
        {
          "text": "候选文字",
          "pinyin": "候选拼音",
          "accent_similarity": "high/medium/low",
          "context_fit": "候选放入上下文后的语义判断",
          "decision": "replace/keep/uncertain",
          "reason": "同时从发音和上下文说明理由"
        }
      ]
    }
  ],
  "changes": [
    {"original": "原片段", "corrected": "修改后", "reason": "修改依据"}
  ]
}
如果没有足够依据改写，corrected_text 应保留原文，changes 必须为空数组，并将疑问写入 uncertainties。"""

    user_prompt = f"""ASR 原始文字：
{raw_text}

整体置信度：{confidence}

逐词信息（文字[无调拼音](置信度)）：
{word_hints}

低于 {LOW_WORD_CONFIDENCE:.2f} 的词：
{json.dumps(low_words, ensure_ascii=False)}

需要重点判断的近似音区域：
{json.dumps(phonetic_zones, ensure_ascii=False)}

请判断这些区域是否存在更符合发音和上下文的候选，并严格按指定 JSON 格式输出。"""

    message = complete_chat(
        settings,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = str(message.get("content") or "").strip()
    return parse_llm_result(content, raw_text)


def parse_llm_result(content: str, raw_text: str) -> dict[str, Any]:
    """从模型文本中提取并校验 JSON；模型未遵循格式时保留原始内容。"""
    candidate = content.strip()
    candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
    candidate = re.sub(r"\s*```$", "", candidate)

    parsed: Any = None
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start >= 0 and end > start:
            try:
                parsed = json.loads(candidate[start:end + 1])
            except json.JSONDecodeError:
                parsed = None

    if not isinstance(parsed, dict):
        return {
            "corrected_text": raw_text,
            "meaning": content,
            "uncertainties": ["模型未按约定的 JSON 格式返回，已保留原始转写。"],
            "changes": [],
            "phonetic_candidates": [],
            "parse_ok": False,
        }

    corrected = str(parsed.get("corrected_text") or raw_text).strip() or raw_text
    meaning = str(parsed.get("meaning") or "").strip()
    uncertainties = parsed.get("uncertainties")
    changes = parsed.get("changes")
    phonetic_candidates = parsed.get("phonetic_candidates")
    if not isinstance(uncertainties, list):
        uncertainties = []
    if not isinstance(changes, list):
        changes = []
    if not isinstance(phonetic_candidates, list):
        phonetic_candidates = []

    normalized_phonetic: list[dict[str, Any]] = []
    for group in phonetic_candidates:
        if not isinstance(group, dict):
            continue
        candidates = group.get("candidates")
        if not isinstance(candidates, list):
            candidates = []
        normalized_phonetic.append({
            "original": str(group.get("original") or ""),
            "pinyin": str(group.get("pinyin") or ""),
            "candidates": [
                {
                    "text": str(candidate.get("text") or ""),
                    "pinyin": str(candidate.get("pinyin") or ""),
                    "accent_similarity": str(candidate.get("accent_similarity") or ""),
                    "context_fit": str(candidate.get("context_fit") or ""),
                    "decision": str(candidate.get("decision") or ""),
                    "reason": str(candidate.get("reason") or ""),
                }
                for candidate in candidates
                if isinstance(candidate, dict)
            ],
        })

    return {
        "corrected_text": corrected,
        "meaning": meaning,
        "uncertainties": [str(item) for item in uncertainties if str(item).strip()],
        "phonetic_candidates": normalized_phonetic,
        "changes": [
            {
                "original": str(item.get("original") or ""),
                "corrected": str(item.get("corrected") or ""),
                "reason": str(item.get("reason") or ""),
            }
            for item in changes
            if isinstance(item, dict)
        ],
        "parse_ok": True,
    }


def build_result(
    wav_path: Path,
    wav_info: dict[str, Any],
    transcript: dict[str, Any],
    correction: dict[str, Any] | None,
    llm_error: str = "",
) -> dict[str, Any]:
    return {
        "file": str(wav_path),
        "wav": wav_info,
        "transcription": {
            "text": transcript.get("text"),
            "confidence": transcript.get("confidence"),
            "language_code": transcript.get("language_code"),
            "transcript_id": transcript.get("id"),
            "audio_duration_seconds": transcript.get("audio_duration"),
            "speech_model_used": transcript.get("speech_model_used"),
            "words": transcript.get("words") or [],
        },
        "llm": correction,
        "llm_error": llm_error or None,
    }


def print_human(result: dict[str, Any]) -> None:
    wav = result["wav"]
    transcription = result["transcription"]
    print(f"文件：{result['file']}")
    print(
        "音频："
        f"{wav['duration_seconds']:.2f} 秒，"
        f"{wav['sample_rate']} Hz，"
        f"{wav['channels']} 声道，"
        f"{wav['sample_width'] * 8}-bit"
    )
    confidence = transcription.get("confidence")
    if isinstance(confidence, (int, float)):
        print(f"ASR 置信度：{confidence:.2%}")
    print(f"\n原始转写：\n{transcription.get('text') or ''}")

    llm = result.get("llm")
    if not isinstance(llm, dict):
        if result.get("llm_error"):
            print(f"\nLLM 调用失败：{result['llm_error']}")
        return

    print(f"\n纠正后：\n{llm.get('corrected_text') or transcription.get('text') or ''}")
    if llm.get("meaning"):
        print(f"\n语义分析：\n{llm['meaning']}")

    phonetic_groups = llm.get("phonetic_candidates") or []
    if phonetic_groups:
        print("\n相似音/口音判断：")
        for group in phonetic_groups:
            original = group.get("original") or ""
            pinyin = group.get("pinyin") or ""
            print(f"- 原始片段：{original}" + (f"（{pinyin}）" if pinyin else ""))
            for candidate in group.get("candidates") or []:
                text = candidate.get("text") or ""
                candidate_pinyin = candidate.get("pinyin") or ""
                similarity = candidate.get("accent_similarity") or ""
                decision = candidate.get("decision") or ""
                reason = candidate.get("reason") or ""
                print(
                    f"  - 候选：{text}"
                    + (f"（{candidate_pinyin}）" if candidate_pinyin else "")
                    + f"；发音接近度：{similarity or '未说明'}；结论：{decision or '未说明'}"
                )
                if candidate.get("context_fit"):
                    print(f"    上下文：{candidate['context_fit']}")
                if reason:
                    print(f"    理由：{reason}")

    uncertainties = llm.get("uncertainties") or []
    if uncertainties:
        print("\n不确定内容：")
        for item in uncertainties:
            print(f"- {item}")

    changes = llm.get("changes") or []
    if changes:
        print("\n纠错记录：")
        for item in changes:
            print(
                f"- {item.get('original')} → {item.get('corrected')}"
                f"（{item.get('reason')}）"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="WAV → AssemblyAI 转写 → LLM 纠错与语义分析"
    )
    parser.add_argument("wav", help="待转写的 WAV 文件路径")
    parser.add_argument(
        "--language",
        default=DEFAULT_LANGUAGE,
        help="ISO 639-1 语言代码，默认 zh",
    )
    parser.add_argument(
        "--wait",
        type=float,
        default=DEFAULT_WAIT_SECONDS,
        help="等待 ASR 任务完成的最长秒数，默认 180",
    )
    parser.add_argument(
        "--raw-only",
        action="store_true",
        help="只做 ASR，不调用 LLM",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="向标准输出打印完整 JSON",
    )
    parser.add_argument(
        "--output",
        help="额外把完整 JSON 保存到指定文件",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    wav_path = Path(args.wav).expanduser().resolve()
    if not wav_path.is_file():
        print(f"错误：文件不存在：{wav_path}", file=sys.stderr)
        return 2

    cfg = load_config()
    api_key = (
        os.environ.get("ASSEMBLYAI_API_KEY", "").strip()
        or str(cfg.get("assemblyai_api_key") or "").strip()
    )
    if not api_key:
        print(
            "错误：未找到 AssemblyAI API Key。\n"
            "请设置环境变量 ASSEMBLYAI_API_KEY，或在 config.json 中添加 "
            '"assemblyai_api_key"。',
            file=sys.stderr,
        )
        return 2

    try:
        wav_info = inspect_wav(wav_path)
        print(
            f"正在上传并转写：{wav_path.name}（{wav_info['duration_seconds']:.2f} 秒）",
            file=sys.stderr,
        )
        transcript = transcribe_wav(
            wav_path,
            api_key=api_key,
            language=args.language,
            wait_seconds=args.wait,
        )
        if args.raw_only:
            print("ASR 完成。", file=sys.stderr)
        else:
            print("ASR 完成，开始调用 LLM 纠错。", file=sys.stderr)
    except (AsrError, httpx.HTTPError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    correction: dict[str, Any] | None = None
    llm_error = ""
    if not args.raw_only:
        try:
            correction = correct_with_llm(transcript, cfg)
        except (AgentError, httpx.HTTPError) as exc:
            llm_error = str(exc)

    result = build_result(wav_path, wav_info, transcript, correction, llm_error)

    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"完整结果已保存：{output_path}", file=sys.stderr)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_human(result)

    return 0 if not llm_error else 3


if __name__ == "__main__":
    _configure_stdio()
    raise SystemExit(main())
