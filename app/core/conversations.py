# -*- coding: utf-8 -*-
"""本地多轮对话持久化。

对话按账号保存到 data/<账号>/conversations/<id>.json。检索时只把最近少量
问答作为上下文发送给模型，避免无限增长；完整对话仍保留在本地供页面恢复。
"""
from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

CONVERSATION_ID_RE = re.compile(r'^[A-Za-z0-9_-]{8,80}$')
MAX_SAVED_TURNS = 40
MAX_SAVED_ROUNDS = 20
MAX_CONTEXT_ROUNDS = 8
MAX_CONTEXT_MESSAGES = 12
MAX_CONTEXT_CHARS = 160000
MAX_TURN_CHARS = 5000
MAX_TITLE_CHARS = 80


def new_conversation_id() -> str:
    return uuid.uuid4().hex


def validate_conversation_id(value: str) -> str:
    conversation_id = str(value or '').strip()
    if not CONVERSATION_ID_RE.fullmatch(conversation_id):
        raise ValueError('对话 ID 格式无效')
    return conversation_id


def _trim(text: Any, limit: int = MAX_TURN_CHARS) -> str:
    value = str(text or '').strip()
    return value if len(value) <= limit else value[:limit] + '…'


def _attachment_context(attachments: Any) -> str:
    rows = []
    for item in attachments or []:
        if not isinstance(item, dict):
            continue
        kind = str(item.get('kind') or '附件')
        name = str(item.get('name') or item.get('url') or kind)
        rows.append(f'{kind}:{name}')
    return '、'.join(rows[:12])


class ConversationStore:
    """一个账号下的本地对话存储。"""

    def __init__(self, data_dir: str):
        self.root = Path(data_dir) / 'conversations'

    def _path(self, conversation_id: str) -> Path:
        conversation_id = validate_conversation_id(conversation_id)
        return self.root / f'{conversation_id}.json'

    def load(self, conversation_id: str) -> dict[str, Any]:
        conversation_id = validate_conversation_id(conversation_id)
        path = self._path(conversation_id)
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(data, dict):
                raise ValueError
        except (OSError, ValueError, TypeError):
            data = {
                'version': 1,
                'id': conversation_id,
                'created_at': datetime.now().isoformat(timespec='seconds'),
                'updated_at': '',
                'turns': [],
            }
        data['id'] = conversation_id
        if not isinstance(data.get('turns'), list):
            data['turns'] = []
        if not isinstance(data.get('messages'), list):
            # v1 兼容：旧对话没有完整模型 transcript，至少还原文本问答。
            data['messages'] = [
                {'role': row.get('role'), 'content': str(row.get('content') or '')}
                for row in data['turns']
                if isinstance(row, dict) and row.get('role') in {'user', 'assistant'}
            ]
        return data

    def save(self, conversation_id: str, record: dict[str, Any]) -> None:
        path = self._path(conversation_id)
        self.root.mkdir(parents=True, exist_ok=True)
        turns = record.get('turns')
        if not isinstance(turns, list):
            turns = []
        messages = record.get('messages')
        if not isinstance(messages, list):
            messages = []
        # 只保留最近完整轮次，但每轮中的 assistant/tool/assistant 序列必须完整。
        grouped: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []
        for message in messages:
            if not isinstance(message, dict) or message.get('role') not in {
                    'user', 'assistant', 'tool'}:
                continue
            if message.get('role') == 'user' and current:
                grouped.append(current)
                current = []
            current.append(message)
        if current:
            grouped.append(current)
        grouped = grouped[-MAX_SAVED_ROUNDS:]
        messages = [message for group in grouped for message in group]
        record = {**record, 'version': 2, 'id': conversation_id,
                  'turns': turns[-MAX_SAVED_TURNS * 2:], 'messages': messages}
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2),
                       encoding='utf-8')
        os.replace(tmp, path)

    def append_exchange(
        self,
        conversation_id: str,
        question: str,
        result: dict[str, Any],
        retrieval_query: str = '',
        selected_usernames: list[str] | None = None,
    ) -> dict[str, Any]:
        record = self.load(conversation_id)
        now = datetime.now().isoformat(timespec='seconds')
        new_messages = result.get('_transcript') or [
            {'role': 'user', 'content': str(question or '').strip()},
            {'role': 'assistant', 'content': str(result.get('answer') or '').strip()},
        ]
        record.setdefault('messages', []).extend(
            message for message in new_messages
            if isinstance(message, dict) and message.get('role') in {'user', 'assistant', 'tool'})
        record.setdefault('title', self._title(record) if record['turns'] else
                          ' '.join(question.split())[:MAX_TITLE_CHARS] or '未命名对话')
        record['turns'].append({
            'role': 'user',
            'content': _trim(question),
            'time': now,
        })
        record['turns'].append({
            'role': 'assistant',
            'content': _trim(result.get('answer') or ''),
            'time': now,
            'retrieval_query': _trim(retrieval_query, 1200),
            'citations': result.get('citations') or [],
            'attachments': result.get('attachments') or [],
            'warning': result.get('warning') or '',
            'transcriptions': result.get('transcriptions') or [],
            'content_reads': result.get('content_reads') or [],
        })
        if selected_usernames is not None:
            record['selected_usernames'] = list(dict.fromkeys(selected_usernames))
        record['updated_at'] = now
        record.setdefault('created_at', now)
        self.save(conversation_id, record)
        return record

    def message_history(self, conversation_id: str,
                        max_rounds: int = MAX_CONTEXT_ROUNDS,
                        max_chars: int = MAX_CONTEXT_CHARS) -> list[dict[str, Any]]:
        """返回可原样重放的模型消息；按完整轮次截断，保证 tool 链合法。"""
        record = self.load(conversation_id)
        grouped: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []
        for raw in record.get('messages', []):
            if not isinstance(raw, dict) or raw.get('role') not in {
                    'user', 'assistant', 'tool'}:
                continue
            message = dict(raw)
            if message.get('role') == 'user' and current:
                grouped.append(current)
                current = []
            current.append(message)
        if current:
            grouped.append(current)
        selected: list[list[dict[str, Any]]] = []
        used = 0
        for group in reversed(grouped):
            cost = len(json.dumps(group, ensure_ascii=False))
            if selected and (len(selected) >= max_rounds or used + cost > max_chars):
                break
            selected.append(group)
            used += cost
        selected.reverse()
        return [message for group in selected for message in group]

    def history(self, conversation_id: str,
                max_messages: int = MAX_CONTEXT_MESSAGES,
                max_chars: int = MAX_CONTEXT_CHARS) -> list[dict[str, str]]:
        record = self.load(conversation_id)
        turns = [row for row in record.get('turns', [])
                 if isinstance(row, dict) and row.get('role') in {'user', 'assistant'}]
        selected: list[dict[str, str]] = []
        used = 0
        for row in reversed(turns):
            content = _trim(row.get('content') or '', MAX_TURN_CHARS)
            if row.get('role') == 'assistant':
                attachments = _attachment_context(row.get('attachments'))
                if attachments:
                    content += '\n上次返回的原件：' + attachments
            cost = len(content) + 20
            if selected and (len(selected) >= max_messages or used + cost > max_chars):
                break
            selected.append({'role': str(row['role']), 'content': content})
            used += cost
        selected.reverse()
        return selected

    @staticmethod
    def _restored_selection(record: dict[str, Any]) -> list[str]:
        saved = record.get('selected_usernames')
        if isinstance(saved, list):
            return list(dict.fromkeys(v for v in saved if isinstance(v, str) and v))
        # Older tool-agent transcripts include the full user-selected chat list.
        # Never infer scope from matched citations or the model's narrower filters.
        for message in reversed(record.get('messages', [])):
            if not isinstance(message, dict) or message.get('role') != 'user':
                continue
            content = str(message.get('content') or '')
            if '\n本轮可选聊天：' not in content:
                break
            try:
                raw = content.rsplit('\n本轮可选聊天：', 1)[1].split('\n', 1)[0]
                chats = json.loads(raw)
                if isinstance(chats, list) and all(isinstance(c, dict) for c in chats):
                    return list(dict.fromkeys(v for c in chats
                                              if isinstance(v := c.get('chat_id') or c.get('username'), str) and v))
            except (ValueError, TypeError):
                pass
            break
        return []

    @staticmethod
    def _title(record: dict[str, Any]) -> str:
        title = record.get('title')
        if isinstance(title, str) and title.strip():
            return title.strip()
        for row in record['turns']:
            if isinstance(row, dict) and row.get('role') == 'user':
                text = ' '.join(str(row.get('content') or '').split())
                if text:
                    return text[:MAX_TITLE_CHARS]
        return '未命名对话'

    def list_conversations(self) -> list[dict[str, Any]]:
        summaries = []
        for path in self.root.glob('*.json'):
            if not CONVERSATION_ID_RE.fullmatch(path.stem) or not path.is_file() or path.is_symlink():
                continue
            record = self.load(path.stem)
            count = sum(isinstance(row, dict) and row.get('role') in ('user', 'assistant')
                        for row in record['turns'])
            if count:
                summaries.append({
                    'conversation_id': path.stem, 'title': self._title(record),
                    'selected_usernames': self._restored_selection(record),
                    'message_count': count,
                    'updated_at': str(record.get('updated_at') or record.get('created_at') or ''),
                })
        return sorted(summaries, key=lambda row: (row['updated_at'], row['conversation_id']), reverse=True)

    def rename(self, conversation_id: str, title: str) -> str:
        title = ' '.join(title.split())
        if not title or len(title) > MAX_TITLE_CHARS:
            raise ValueError(f'对话名称必须为 1–{MAX_TITLE_CHARS} 个字符')
        if not self._path(conversation_id).is_file():
            raise FileNotFoundError
        record = self.load(conversation_id)
        if not record['turns']:
            raise FileNotFoundError
        record['title'] = title
        self.save(conversation_id, record)
        return title

    def delete(self, conversation_id: str) -> None:
        self._path(conversation_id).unlink()

    def public(self, conversation_id: str) -> dict[str, Any]:
        record = self.load(conversation_id)
        turns = []
        for row in record.get('turns', []):
            if not isinstance(row, dict) or row.get('role') not in {'user', 'assistant'}:
                continue
            turns.append({
                'role': row['role'],
                'content': str(row.get('content') or ''),
                'time': str(row.get('time') or ''),
                'citations': row.get('citations') or [],
                'attachments': row.get('attachments') or [],
                'warning': row.get('warning') or '',
                'transcriptions': row.get('transcriptions') or [],
                'content_reads': row.get('content_reads') or [],
            })
        return {
            'conversation_id': conversation_id,
            'title': self._title(record) if turns else '',
            'selected_usernames': self._restored_selection(record),
            'turns': turns,
            'created_at': record.get('created_at') or '',
            'updated_at': record.get('updated_at') or '',
        }
