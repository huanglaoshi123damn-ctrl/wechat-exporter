# -*- coding: utf-8 -*-
"""聊天附件内容读取：原文件信息、文档文本与图片 OCR。"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Any

MAX_DOCUMENT_CHARS = 12000
MAX_OCR_CHARS = 8000


def has_attachment_intent(question: str) -> bool:
    return bool(re.search(
        r'简历|文件|附件|原件|pdf|docx?|图片|照片|截图|图像|表情|贴纸|'
        r'视频|录像|语音|录音|音频|链接|网址|小程序|音乐|聊天记录|合并转发|'
        r'发过|最近发|打开|下载',
        question or '', flags=re.IGNORECASE))


def needs_document_text(question: str) -> bool:
    return bool(re.search(r'简历|pdf|docx?|内容|写了|写了什么|要求|经历|项目|能力', question or '', flags=re.IGNORECASE))


def needs_image_ocr(question: str) -> bool:
    return bool(re.search(r'图片.*(内容|什么|识别|文字|截图|看)|看.*(图片|截图)|照片.*(内容|什么)|识别.*(图片|文字)', question or ''))


def attachment_path(message: dict[str, Any]) -> str:
    content = message.get('content') or {}
    kind = str(message.get('kind') or message.get('type') or '')
    path = ''
    if kind == 'file':
        path = str(content.get('file_path') or '')
    elif kind == 'video':
        original = str(message.get('original_media') or '')
        path = original if original and os.path.isfile(original) else str(message.get('media') or '')
    elif kind in {'image', 'voice', 'sticker'}:
        path = str(message.get('media') or '')
    # 视频封面只能用于预览，不能把封面误判成“视频原文件可用”。
    return path if path and os.path.isfile(path) else ''


def attachment_url(message: dict[str, Any]) -> str:
    content = message.get('content') or {}
    raw = str(content.get('url') or content.get('search_url') or '').strip()
    return raw if re.match(r'^https?://', raw, re.IGNORECASE) else ''


def attachment_name(message: dict[str, Any]) -> str:
    content = message.get('content') or {}
    if content.get('file_name'):
        return str(content['file_name'])
    title = str(content.get('title') or '').strip()
    if title:
        return title
    path = attachment_path(message)
    if path:
        return os.path.basename(path)
    url = attachment_url(message)
    if url:
        return re.sub(r'^https?://', '', url).split('/')[0]
    return ''


def attachment_meta(message: dict[str, Any]) -> dict[str, Any]:
    content = message.get('content') or {}
    raw_kind = str(message.get('kind') or message.get('type') or 'text')
    path = attachment_path(message)
    url = attachment_url(message)
    if raw_kind == 'sticker':
        kind = 'image'
    elif url and raw_kind not in {'file', 'image', 'video', 'voice'}:
        kind = 'link'
    else:
        kind = raw_kind
    poster = str(message.get('poster') or '') if os.path.isfile(str(message.get('poster') or '')) else ''
    return {
        'kind': kind,
        'raw_kind': raw_kind,
        'name': attachment_name(message),
        'path': path,
        'url': url,
        'poster': poster,
        'available': bool(path or url),
        'missing_text': str(content.get('text') or message.get('text') or ''),
    }


def exact_search_attachment(store: Any, row: dict[str, Any]) -> dict[str, Any] | None:
    """把一条精确文件命中解析成前端卡片，不读取文件正文或图片。"""
    if row.get('kind') != 'file':
        return None
    filenames = row.get('filename')
    if not isinstance(filenames, (list, tuple)) or not filenames:
        return None
    name = filenames[0]
    if not isinstance(name, str) or not name:
        return None

    try:
        ts = int(row.get('ts') or 0)
    except (TypeError, ValueError):
        ts = 0
    path = ''
    finder = getattr(store, '_find_attachment', None)
    if callable(finder):
        try:
            entry = finder(name, 0, ts)
            if isinstance(entry, dict):
                raw_path = entry.get('path')
            elif isinstance(entry, (str, os.PathLike)):
                raw_path = entry
            else:
                raw_path = getattr(entry, 'path', '')
            candidate = os.fsdecode(os.fspath(raw_path)) if raw_path else ''
            if candidate and os.path.isfile(candidate):
                path = candidate
        except Exception:  # noqa: BLE001 - 定位失败应保留缺失卡片而不影响搜索
            path = ''

    return {
        'path': path,
        'name': name,
        'available': bool(path),
        'evidence_id': str(row.get('message_id') or ''),
        'username': str(row.get('chat_id') or ''),
        'chat_name': str(row.get('chat_name') or row.get('chat_id') or ''),
        'sender': str(row.get('sender') or ''),
        'time': str(row.get('time') or ''),
        'ts': ts,
        'kind': 'file',
        'url': '',
        'poster': '',
    }


def exact_search_media_card(store, row, ref):
    """Build a card from local media only. No downloads or content analysis."""
    kind = row['kind']
    labels = {'image': '图片', 'video': '视频', 'sticker': '表情包', 'voice': '语音'}
    if kind not in labels:
        return None
    message = None
    status = 'lookup_failed'
    resolver = getattr(store, 'resolve_exact_media', None)
    if ref is not None and callable(resolver):
        try:
            message = resolver(row, ref)
        except Exception:  # Media lookup failure must not discard the message evidence.
            pass
    meta = attachment_meta(message) if message else {}
    if message:
        status = 'available' if meta.get('path') else message.get('media_status', 'not_found')
    return {
        'evidence_id': row['message_id'], 'username': row['chat_id'],
        'chat_name': row['chat_name'], 'sender': row['sender'], 'time': row['time'],
        'ts': row['ts'], 'kind': 'image' if kind == 'sticker' else kind,
        'name': labels[kind], 'path': meta.get('path', ''),
        'available': bool(meta.get('path')), 'media_status': status,
        'url': '', 'poster': meta.get('poster', ''),
    }


def extract_document_text(path: str, max_chars: int = MAX_DOCUMENT_CHARS) -> str:
    """本地提取 PDF/DOCX/TXT 文本；缺失依赖或损坏时返回空串。"""
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == '.pdf':
            from pypdf import PdfReader
            reader = PdfReader(path)
            parts = []
            total = 0
            for page in reader.pages:
                text = (page.extract_text() or '').strip()
                if not text:
                    continue
                parts.append(text)
                total += len(text)
                if total >= max_chars:
                    break
            return '\n\n'.join(parts)[:max_chars]
        if ext == '.docx':
            from docx import Document
            doc = Document(path)
            parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    values = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if values:
                        parts.append(' | '.join(values))
            return '\n'.join(parts)[:max_chars]
        if ext in {'.txt', '.md', '.csv', '.json', '.log'}:
            for encoding in ('utf-8-sig', 'utf-8', 'gb18030'):
                try:
                    with open(path, 'r', encoding=encoding, errors='strict') as handle:
                        return handle.read(max_chars)
                except UnicodeDecodeError:
                    continue
    except Exception:  # noqa: BLE001
        return ''
    return ''


@lru_cache(maxsize=1)
def _ocr_engine():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def ocr_image(path: str, max_chars: int = MAX_OCR_CHARS) -> str:
    """本地 OCR 图片；模型缺失或识别失败时不影响原图打开。"""
    try:
        result, _elapsed = _ocr_engine()(path)
        lines = []
        for row in result or []:
            if isinstance(row, (list, tuple)) and len(row) >= 2:
                text = str(row[1] or '').strip()
                if text:
                    lines.append(text)
        return '\n'.join(lines)[:max_chars]
    except Exception:  # noqa: BLE001
        return ''


def enrich_message(message: dict[str, Any], question: str) -> dict[str, Any]:
    """补充原文件可用性和必要的内容摘要。"""
    meta = attachment_meta(message)
    kind = meta['kind']
    lines = []
    if kind == 'file':
        status = '原件可用，可打开或下载' if meta['available'] else '原件缺失'
        lines.append(f"文件：{meta['name'] or meta['missing_text']}；{status}")
        if meta['available'] and needs_document_text(question):
            extracted = extract_document_text(meta['path'])
            lines.append('文件正文提取：' + (extracted if extracted else '未能提取到文字（可能是扫描版或加密文件）'))
    elif kind == 'image':
        status = '图片原件可用，可打开原图' if meta['available'] else '图片原件缺失（聊天记录只保留过期提示）'
        lines.append(f"图片：{status}")
        if meta['available'] and needs_image_ocr(question):
            ocr = ocr_image(meta['path'])
            lines.append('图片 OCR：' + (ocr if ocr else '未能识别出文字'))
    elif kind == 'video':
        status = '视频原件可用，可打开播放' if meta['available'] else '视频原件缺失'
        lines.append(f"视频：{status}")
    elif kind == 'voice':
        status = '语音原件可用，可播放或下载' if meta['available'] else '语音原件缺失（聊天记录只保留过期提示）'
        lines.append(f"语音：{status}")
    elif kind == 'link':
        status = f"链接可用：{meta['url']}" if meta['url'] else '链接不可用'
        lines.append(status)
    elif kind == 'chat_history':
        records = meta.get('missing_text') or ''
        lines.append(f'合并转发记录：{records[:120]}')
    return meta | {'content_text': '\n'.join(lines)}
