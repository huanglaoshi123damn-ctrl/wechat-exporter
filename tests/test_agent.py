# -*- coding: utf-8 -*-
"""聊天智能体的本地路由与离线分析测试。"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core import agent, attachment_content, conversations, media, offline  # noqa: E402


class FakeStore:
    def __init__(self):
        self.messages_by_chat = {
            'c1': [
                {'local_id': 1, 'ts': 1767225600, 'time': '2026-01-01 10:00:00',
                 'sender': '客户', 'kind': 'text', 'text': '我们想做单细胞项目，预算 20 万，周期两个月。'},
                {'local_id': 2, 'ts': 1767225660, 'time': '2026-01-01 10:01:00',
                 'sender': '我', 'kind': 'text', 'text': '可以，周五前发方案。联系电话 13800138000。'},
                {'local_id': 3, 'ts': 1767225720, 'time': '2026-01-01 10:02:00',
                 'sender': '客户', 'kind': 'file', 'text': '需求说明.pdf'},
            ],
            'c2': [
                {'local_id': 4, 'ts': 1767225780, 'time': '2026-01-01 10:03:00',
                 'sender': '我', 'kind': 'text', 'text': '这个聊天不能被读取。'},
            ],
        }

    def messages(self, username, limit=None, **kwargs):
        return self.messages_by_chat.get(username, [])[-limit:] if limit else self.messages_by_chat.get(username, [])


    def iter_exact_messages(self, chat_ids, _on_error, **_bounds):
        for chat_id in chat_ids:
            for row in self.messages_by_chat.get(chat_id, []):
                file = row['kind'] == 'file'
                yield {**{k: v for k, v in row.items() if k not in ('text', 'time')},
                       'chat_id': chat_id, 'shard': 'fake.db', 'sort_seq': 0,
                       'sender_wxid': row['sender'], 'body': [] if file else [row['text']],
                       'filename': [row['text']] if file else []}


def test_local_model_url_guard():
    assert agent.normalize_base_url('127.0.0.1:11434') == 'http://127.0.0.1:11434/v1'
    assert agent.is_local_model_url('http://localhost:1234/v1') is True
    assert agent.is_local_model_url('https://api.example.com/v1') is False


def test_exact_search_schema_and_prompt_define_grouped_semantics():
    parameters = agent.SEARCH_TOOL['function']['parameters']['properties']
    assert parameters['group_by']['enum'] == ['kind']
    assert parameters['limit_per_group']['default'] == 1
    assert parameters['limit_per_group']['minimum'] == 1
    assert parameters['limit_per_group']['maximum'] == 20
    assert 'group_by=kind' in agent.SEARCH_TOOL['function']['description']
    assert 'limit_per_group=1' in agent.SEARCH_TOOL['function']['description']

    prompt = agent._agent_system_prompt()
    assert '转账、图片、视频' in prompt
    assert 'group_by=kind' in prompt
    assert 'limit_per_group=1' in prompt
    assert '对应 kind 的 matches 为空' in prompt
    assert '全局 matches' in prompt
    assert '暂不支持 cursor' in prompt


def test_build_evidence_is_scoped_to_selected_chats():
    store = FakeStore()
    sessions = [
        {'username': 'c1', 'name': '客户群'},
        {'username': 'c2', 'name': '其他聊天'},
    ]
    settings = agent.AgentSettings(max_messages_per_chat=20, max_evidence_items=20)
    bundle = agent.build_evidence(store, sessions, ['c1'], '客户想做什么', settings)
    assert bundle['selected_chats'] == ['c1']
    assert bundle['loaded_counts'] == {'c1': 3}
    assert all(item['username'] == 'c1' for item in bundle['evidence'])
    assert all(item['evidence_id'].startswith('E') for item in bundle['evidence'])


def test_offline_analyzers_cover_common_questions():
    evidence = [
        {'evidence_id': 'E1', 'text': '我们想做单细胞项目，预算 20 万，周期两个月。',
         'message': {'kind': 'text', 'sender': '客户', 'time': '2026-01-01 10:00', 'ts': 1}},
        {'evidence_id': 'E2', 'text': '待办：周五前发方案，联系电话 13800138000。',
         'message': {'kind': 'text', 'sender': '我', 'time': '2026-01-01 10:01', 'ts': 2}},
    ]
    requirements = offline.answer('客户想要什么', evidence, '本地模型未连接')
    assert '需求/诉求' in requirements
    assert '单细胞' in requirements
    todos = offline.answer('整理待办', evidence, '本地模型未连接')
    assert '待办' in todos
    contacts = offline.answer('联系方式', evidence, '本地模型未连接')
    assert '13800138000' in contacts


def test_answer_question_falls_back_without_model(monkeypatch):
    monkeypatch.setattr(agent, 'resolve_model_status', lambda cfg: {
        'reachable': False, 'configured': False, 'base_url': '', 'model': '',
        'note': '未发现本地模型，当前使用本地摘录模式',
    })
    result = agent.answer_question(
        FakeStore(),
        [{'username': 'c1', 'name': '客户群'}],
        ['c1'], '帮我梳理需求', {},
    )
    assert result['mode'] == 'extractive'
    assert result['coverage']['selected_chats'] == ['c1']
    assert '单细胞' in result['answer']
    assert result['citations']


def test_answer_question_uses_one_tool_call_chain(monkeypatch):
    monkeypatch.setattr(agent, 'resolve_model_status', lambda cfg: {
        'reachable': True, 'configured': True,
        'base_url': 'http://127.0.0.1:11434/v1', 'model': 'test-model', 'note': '',
    })
    calls = []

    def fake_complete(_settings, messages, tools=None, tool_choice=None):
        calls.append((list(messages), tool_choice))
        if not any(row.get('role') == 'tool' for row in messages):
            return {
                'role': 'assistant', 'content': '',
                'tool_calls': [{
                    'id': 'call_1', 'type': 'function',
                    'function': {
                        'name': 'search_wechat_messages',
                        'arguments': json.dumps({
                            'chat_ids': ['c1'], 'kinds': ['text'],
                            'text': {'terms': ['单细胞']},
                        }, ensure_ascii=False),
                    },
                }],
            }
        match = json.loads(messages[-1]['content'])['matches'][0]
        return {'role': 'assistant', 'content': f"这是模型答案 [{match['message_id']}]"}

    monkeypatch.setattr(agent, 'complete_chat', fake_complete)
    result = agent.answer_question(
        FakeStore(),
        [{'username': 'c1', 'name': '客户群'}],
        ['c1'], '帮我梳理需求', {},
    )
    assert result['mode'] == 'llm'
    assert result['answer'] == f"这是模型答案 [{result['citations'][0]['message_id']}]"
    assert result['model']['name'] == 'test-model'
    assert len(calls) == 2
    assert calls[1][0][-1]['role'] == 'tool'
    roles = [row['role'] for row in result['_transcript']]
    assert roles == ['user', 'assistant', 'tool', 'assistant']


def test_media_plan_forces_matching_original_cards_only(tmp_path):
    voice = tmp_path / 'voice.wav'
    voice.write_bytes(b'RIFF-test')
    messages = [
        {'local_id': 1, 'ts': 100, 'time': '2026-01-01 10:00:00',
         'sender': '我', 'kind': 'voice', 'text': '[语音 6s]',
         'media': str(voice), 'content': {}},
        {'local_id': 2, 'ts': 200, 'time': '2026-01-01 11:00:00',
         'sender': '客户', 'kind': 'chat_history', 'text': '[聊天记录]',
         'media': '', 'content': {'records': [{
             'kind': 'image', 'text': '[图片]', 'title': '转发图片',
             'media': str(tmp_path / 'missing.jpg'),
         }]}},
    ]
    plan = agent.heuristic_plan('我最近发的一条语音是什么')
    assert plan['needs_original'] is True
    bundle = agent.build_evidence(
        AttachmentStore(messages),
        [{'username': 'c1', 'name': '客户群'}],
        ['c1'], '我最近发的一条语音是什么',
        agent.AgentSettings(max_context_chars=120000), plan=plan,
    )
    assert bundle['attachments'], bundle
    assert {row['kind'] for row in bundle['attachments']} == {'voice'}
    assert bundle['attachments'][0]['path'] == str(voice)


def test_conversation_store_persists_multi_turn_history_and_limits_context(tmp_path):
    store = conversations.ConversationStore(str(tmp_path))
    conversation_id = conversations.new_conversation_id()
    transcript = [
        {'role': 'user', 'content': '用户问题：最近发的文件\n本轮可选聊天：[]'},
        {'role': 'assistant', 'content': '', 'tool_calls': [{
            'id': 'call_1', 'type': 'function',
            'function': {'name': 'search_wechat_messages', 'arguments': '{}'},
        }]},
        {'role': 'tool', 'tool_call_id': 'call_1',
         'name': 'search_wechat_messages', 'content': '{"status": "complete", "matches": []}'},
        {'role': 'assistant', 'content': '最新文件是 latest.xlsx。'},
    ]
    result = {
        'answer': '最新文件是 latest.xlsx。',
        'attachments': [{'kind': 'file', 'name': 'latest.xlsx', 'path': 'x'}],
        'citations': [{'evidence_id': 'E1'}],
        '_transcript': transcript,
    }
    store.append_exchange(conversation_id, '最近发的文件', result, '最近发的文件')
    history = store.history(conversation_id)
    assert [row['role'] for row in history] == ['user', 'assistant']
    assert history[0]['content'] == '最近发的文件'
    assert 'latest.xlsx' in history[1]['content']
    raw_history = store.message_history(conversation_id)
    assert [row['role'] for row in raw_history] == ['user', 'assistant', 'tool', 'assistant']
    assert raw_history == transcript
    restored = store.public(conversation_id)
    assert restored['turns'][1]['attachments'][0]['name'] == 'latest.xlsx'
    assert restored['selected_usernames'] == []
    with pytest.raises(ValueError):
        store.load('../outside')


def test_followup_inherits_previous_file_type_and_retrieval_context():
    history = [
        {'role': 'user', 'content': '最近发的文件'},
        {'role': 'assistant', 'content': '最新文件是 latest.xlsx。',
         'attachments': [{'kind': 'file', 'name': 'latest.xlsx'}]},
    ]
    plan = agent.heuristic_plan('第二个是什么', history=history)
    assert '最近发的文件' in plan['retrieval_query']
    assert plan['message_kinds'] == ['file']
    assert plan['strict_kinds'] is True
    assert plan['latest_only'] is True


def test_tool_call_runs_before_local_evidence_operations(monkeypatch):
    events = []

    def fake_model(_settings, messages, tools=None, tool_choice=None):
        if not any(row.get('role') == 'tool' for row in messages):
            events.append('tool_call')
            return {
                'role': 'assistant', 'content': '',
                'tool_calls': [{
                    'id': 'call_file', 'type': 'function',
                    'function': {
                        'name': 'search_wechat_messages',
                        'arguments': json.dumps({
                            'chat_ids': ['c1'], 'kinds': ['file'], 'limit': 1,
                            'text': {'terms': ['需求'], 'fields': ['filename']},
                        }, ensure_ascii=False),
                    },
                }],
            }
        events.append('answer')
        match = json.loads(messages[-1]['content'])['matches'][0]
        return {'role': 'assistant', 'content': f"已找到文件 [{match['message_id']}]"}

    monkeypatch.setattr(agent, 'resolve_model_status', lambda cfg: {
        'reachable': True, 'configured': True,
        'base_url': 'http://127.0.0.1:11434/v1', 'model': 'test-model', 'note': '',
    })
    monkeypatch.setattr(agent, 'complete_chat', fake_model)
    original_search = agent.search_messages

    def tracked_search(*args, **kwargs):
        events.append('exact-search')
        return original_search(*args, **kwargs)

    monkeypatch.setattr(agent, 'search_messages', tracked_search)
    result = agent.answer_question(
        FakeStore(), [{'username': 'c1', 'name': '客户群'}],
        ['c1'], '最近一个文件', {},
    )
    assert events == ['tool_call', 'exact-search', 'answer'], events
    assert result['planner']['mode'] == 'llm-tool'
    assert result['plan']['kinds'] == ['file']
    assert len(result['attachments']) == 1
    assert result['attachments'][0]['name'] == '需求说明.pdf'
    assert result['attachments'][0]['path'] == ''
    assert result['attachments'][0]['available'] is False
    assert result['citations'][0]['attachment_available'] is False
    assert result['mode'] == 'llm'


def test_exact_file_search_builds_deduped_attachment_cards(tmp_path, monkeypatch):
    available = tmp_path / '合同.pdf'
    available.write_bytes(b'%PDF-synthetic')
    unrelated = tmp_path / 'unrelated.pdf'
    unrelated.write_bytes(b'%PDF-unrelated')

    class ExactStore:
        data_dir = str(tmp_path)
        my_wxid = 'wxid_owner'

        def __init__(self):
            self.lookups = []
            self.rows = [
                {'chat_id': 'c1', 'shard': 'synthetic_0.db', 'local_id': 1,
                 'ts': 100, 'sort_seq': 0, 'kind': 'file',
                 'sender_wxid': 'wxid_owner', 'sender': '我',
                 'body': [], 'filename': ['合同.pdf']},
                {'chat_id': 'c1', 'shard': 'synthetic_0.db', 'local_id': 2,
                 'ts': 200, 'sort_seq': 0, 'kind': 'file',
                 'sender_wxid': 'wxid_other', 'sender': '客户',
                 'body': [], 'filename': ['已删除.pdf']},
            ]

        def iter_exact_messages(self, chat_ids, _on_error, **_bounds):
            for row in self.rows:
                if row['chat_id'] in chat_ids:
                    yield dict(row)

        def _find_attachment(self, name, size, ts):
            self.lookups.append((name, size, ts))
            if name == '合同.pdf':
                return SimpleNamespace(path=str(available))
            if name == '已删除.pdf':
                return None
            return SimpleNamespace(path=str(unrelated))

    store = ExactStore()

    def search_call(index):
        return {
            'type': 'function', 'id': f'call_{index}',
            'function': {
                'name': 'search_wechat_messages',
                'arguments': json.dumps({'chat_ids': ['c1'], 'kinds': ['file']}),
            },
        }

    def model(_settings, messages, tools=None, tool_choice=None):
        if not any(row.get('role') == 'tool' for row in messages):
            return {'role': 'assistant', 'tool_calls': [search_call(1), search_call(2)]}
        return {'role': 'assistant', 'content': '已找到两个文件。'}

    monkeypatch.setattr(agent, 'resolve_model_status', lambda _cfg: {
        'reachable': True, 'configured': True,
        'base_url': 'http://127.0.0.1:11434/v1', 'model': 'test-model', 'note': '',
    })
    monkeypatch.setattr(agent, 'complete_chat', model)
    monkeypatch.setattr(
        attachment_content, 'extract_document_text',
        lambda *_args, **_kwargs: pytest.fail('exact search must not read document text'))
    monkeypatch.setattr(
        attachment_content, 'ocr_image',
        lambda *_args, **_kwargs: pytest.fail('exact search must not run OCR'))

    result = agent.answer_question(
        store, [{'username': 'c1', 'name': '合成聊天'}], ['c1'], '列出文件', {})

    cards = {row['name']: row for row in result['attachments']}
    assert set(cards) == {'合同.pdf', '已删除.pdf'}
    expected_fields = {
        'path', 'name', 'available', 'evidence_id', 'username', 'chat_name',
        'sender', 'time', 'ts', 'kind',
    }
    assert all(expected_fields <= set(row) for row in cards.values())
    assert cards['合同.pdf']['path'] == str(available)
    assert cards['合同.pdf']['available'] is True
    assert cards['已删除.pdf']['path'] == ''
    assert cards['已删除.pdf']['available'] is False
    assert cards['合同.pdf']['username'] == 'c1'
    assert cards['合同.pdf']['chat_name'] == '合成聊天'
    assert cards['合同.pdf']['kind'] == 'file'
    assert cards['合同.pdf']['evidence_id'].startswith('m_')
    assert cards['合同.pdf']['time']

    assert store.lookups == [('已删除.pdf', 0, 200), ('合同.pdf', 0, 100)]
    citations = {row['attachment_name']: row for row in result['citations']}
    assert citations['合同.pdf']['file_path'] == str(available)
    assert citations['合同.pdf']['attachment_available'] is True
    assert citations['已删除.pdf']['file_path'] == ''
    assert citations['已删除.pdf']['attachment_available'] is False

    tool_payload = json.dumps(result['searches'], ensure_ascii=False)
    transcript_payload = json.dumps(
        [row for row in result['_transcript'] if row.get('role') == 'tool'],
        ensure_ascii=False,
    )
    assert str(available) not in tool_payload + transcript_payload
    assert str(unrelated) not in tool_payload + transcript_payload
    assert len(result['attachments']) == len(cards) == 2

def test_grouped_exact_search_groups_feed_deduplicated_citations_and_cards(
        tmp_path, monkeypatch):
    available = tmp_path / 'grouped.pdf'
    available.write_bytes(b'%PDF-grouped')

    class GroupedExactStore:
        data_dir = str(tmp_path)
        my_wxid = 'wxid_owner'

        def iter_exact_messages(self, chat_ids, _on_error, **_bounds):
            rows = [
                {'chat_id': 'c1', 'shard': 'synthetic_0.db', 'local_id': 1,
                 'ts': 100, 'sort_seq': 0, 'kind': 'file',
                 'sender_wxid': 'wxid_owner', 'sender': '我',
                 'body': [], 'filename': ['grouped.pdf']},
                {'chat_id': 'c1', 'shard': 'synthetic_0.db', 'local_id': 2,
                 'ts': 200, 'sort_seq': 0, 'kind': 'image',
                 'sender_wxid': 'wxid_other', 'sender': '客户',
                 'body': ['合成图片'], 'filename': []},
            ]
            for row in rows:
                if row['chat_id'] in chat_ids:
                    yield dict(row)

        def _find_attachment(self, name, size, ts):
            if name == 'grouped.pdf':
                return SimpleNamespace(path=str(available))
            return None

    query = {
        'chat_ids': ['c1'], 'kinds': ['file', 'image'],
        'group_by': 'kind', 'limit_per_group': 1,
    }

    def model(_settings, messages, tools=None, tool_choice=None):
        if not any(row.get('role') == 'tool' for row in messages):
            return {'role': 'assistant', 'tool_calls': [{
                'id': 'call_grouped', 'type': 'function',
                'function': {'name': 'search_wechat_messages',
                             'arguments': json.dumps(query, ensure_ascii=False)},
            }]}
        payload = json.loads(messages[-1]['content'])
        assert list(payload['groups']) == ['file', 'image']
        assert len(payload['groups']['file']['matches']) == 1
        assert len(payload['groups']['image']['matches']) == 1
        ids = [payload['groups'][kind]['matches'][0]['message_id']
               for kind in ('file', 'image')]
        return {'role': 'assistant', 'content': f"[{ids[0]}] [{ids[1]}]"}

    monkeypatch.setattr(agent, 'resolve_model_status', lambda _cfg: {
        'reachable': True, 'configured': True,
        'base_url': 'http://127.0.0.1:11434/v1', 'model': 'test-model', 'note': '',
    })
    monkeypatch.setattr(agent, 'complete_chat', model)
    monkeypatch.setattr(
        attachment_content, 'extract_document_text',
        lambda *_args, **_kwargs: pytest.fail('exact search must not read document text'))
    monkeypatch.setattr(
        attachment_content, 'ocr_image',
        lambda *_args, **_kwargs: pytest.fail('exact search must not run OCR'))

    result = agent.answer_question(
        GroupedExactStore(), [{'username': 'c1', 'name': '合成聊天'}],
        ['c1'], '最近一份文件和一张图片', {})

    assert [row['kind'] for row in result['citations']] == ['file', 'image']
    assert len({row['message_id'] for row in result['citations']}) == 2
    assert len(result['attachments']) == 2
    assert result['attachments'][0]['name'] == 'grouped.pdf'
    assert result['attachments'][1]['kind'] == 'image'
    assert result['attachments'][1]['available'] is False
    assert result['attachments'][0]['evidence_id'] == result['citations'][0]['message_id']
    tool_payload = json.dumps(
        [row for row in result['_transcript'] if row.get('role') == 'tool'],
        ensure_ascii=False,
    )
    assert str(available) not in tool_payload


def test_exact_search_file_hits_build_only_matching_cards(tmp_path, monkeypatch):
    available = tmp_path / 'matched.pdf'
    available.write_bytes(b'%PDF-matched')
    unrelated = tmp_path / 'unrelated.pdf'
    unrelated.write_bytes(b'%PDF-unrelated')

    class ExactStore:
        my_wxid = 'wxid_owner'
        data_dir = str(tmp_path)

        def __init__(self):
            self.lookups = []

        def iter_exact_messages(self, chat_ids, _on_error, **_bounds):
            yield {
                'chat_id': 'c1', 'shard': 'synthetic.db', 'local_id': 1,
                'ts': 100, 'sort_seq': 0, 'kind': 'file',
                'sender_wxid': 'wxid_owner', 'sender': '我',
                'body': [], 'filename': ['matched.pdf'],
            }
            yield {
                'chat_id': 'c1', 'shard': 'synthetic.db', 'local_id': 2,
                'ts': 200, 'sort_seq': 0, 'kind': 'file',
                'sender_wxid': 'wxid_owner', 'sender': '我',
                'body': [], 'filename': ['missing.pdf'],
            }
            yield {
                'chat_id': 'c1', 'shard': 'synthetic.db', 'local_id': 3,
                'ts': 300, 'sort_seq': 0, 'kind': 'text',
                'sender_wxid': 'wxid_owner', 'sender': '我',
                'body': ['not an attachment'], 'filename': [],
            }

        def _find_attachment(self, name, size, ts):
            self.lookups.append((name, size, ts))
            if name == 'matched.pdf':
                return SimpleNamespace(path=str(available))
            if name == 'missing.pdf':
                return None
            return SimpleNamespace(path=str(unrelated))

    store = ExactStore()
    query = {'chat_ids': ['c1'], 'kinds': ['file']}

    def fake_model(_settings, messages, tools, tool_choice):
        if not any(row.get('role') == 'tool' for row in messages):
            return {'role': 'assistant', 'tool_calls': [{
                'id': 'exact-file', 'type': 'function',
                'function': {'name': 'search_wechat_messages',
                             'arguments': json.dumps(query)},
            }]}
        payload = json.loads(messages[-1]['content'])
        return {'role': 'assistant', 'content':
                f"命中 [{payload['matches'][0]['message_id']}]"}

    monkeypatch.setattr(agent, 'resolve_model_status', lambda cfg: {
        'reachable': True, 'configured': True,
        'base_url': 'http://127.0.0.1:11434/v1', 'model': 'test-model', 'note': '',
    })
    monkeypatch.setattr(agent, 'complete_chat', fake_model)
    result = agent.answer_question(
        store, [{'username': 'c1', 'name': '合成聊天'}], ['c1'],
        '找文件', {})

    cards = {row['name']: row for row in result['attachments']}
    assert set(cards) == {'matched.pdf', 'missing.pdf'}
    assert cards['matched.pdf']['path'] == str(available)
    assert cards['matched.pdf']['available'] is True
    assert cards['missing.pdf']['path'] == ''
    assert cards['missing.pdf']['available'] is False
    assert cards['matched.pdf']['username'] == 'c1'
    assert cards['matched.pdf']['chat_name'] == '合成聊天'
    assert cards['matched.pdf']['kind'] == 'file'
    assert all(row['name'] != 'unrelated.pdf' for row in result['attachments'])
    assert set(store.lookups) == {('matched.pdf', 0, 100), ('missing.pdf', 0, 200)}
    assert len(store.lookups) == 2
    citations = {row['attachment_name']: row for row in result['citations']}
    assert citations['matched.pdf']['file_path'] == str(available)
    assert citations['matched.pdf']['attachment_available'] is True
    assert citations['missing.pdf']['file_path'] == ''
    tool_text = json.dumps(result['searches'], ensure_ascii=False)
    assert str(available) not in tool_text
    assert str(unrelated) not in tool_text


def test_agent_query_persists_and_reuses_multi_turn_context(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app.api import routes

    cfg = {
        'wechat_root': str(tmp_path / 'wechat'),
        'data_dir': str(tmp_path / 'data'),
        'media_dir': str(tmp_path / 'media'),
        'export_dir': str(tmp_path / 'exports'),
    }
    account = {'folder': 'wxid_demo', 'username': 'wxid_demo',
               'base_dir': str(tmp_path / 'wechat' / 'wxid_demo'),
               'db_dir': str(tmp_path / 'wechat' / 'wxid_demo' / 'db_storage')}

    class Store:
        def sessions(self):
            return [{'username': 'c1', 'name': '客户群', 'count': 1}]

    seen_history = []

    def fake_answer(_store, _sessions, _usernames, question, _cfg, history=None):
        seen_history.append(list(history or []))
        return {
            'answer': f'回答：{question}',
            'mode': 'llm', 'warning': '', 'citations': [], 'attachments': [],
            'coverage': {'selected_chats': ['c1'], 'messages_loaded': {'c1': 1},
                         'evidence_count': 0, 'scope': '仅限用户勾选的聊天'},
            'model': {'base_url': 'x', 'name': 'm', 'mode': 'llm'},
            'planner': {'mode': 'heuristic'}, 'plan': {},
            'retrieval_query': question,
        }

    monkeypatch.setattr(routes, 'load_config', lambda: cfg)
    monkeypatch.setattr(routes, 'get_account', lambda _cfg, _folder: account)
    monkeypatch.setattr(routes, 'make_store', lambda _cfg, _acc: Store())
    monkeypatch.setattr(routes.agent, 'answer_question', fake_answer)
    client = TestClient(routes.create_app(''))

    first = client.post('/api/agent/query', json={
        'account': 'wxid_demo', 'usernames': ['c1'], 'question': '最近发的文件',
    })
    assert first.status_code == 200, first.text
    conversation_id = first.json()['conversation_id']
    assert seen_history[0] == []

    second = client.post('/api/agent/query', json={
        'account': 'wxid_demo', 'usernames': ['c1'], 'question': '第二个是什么',
        'conversation_id': conversation_id,
    })
    assert second.status_code == 200, second.text
    assert [row['role'] for row in seen_history[1]] == ['user', 'assistant']
    assert seen_history[1][0]['content'] == '最近发的文件'

    restored = client.get('/api/agent/conversation', params={
        'account': 'wxid_demo', 'conversation_id': conversation_id,
    })
    assert restored.status_code == 200, restored.text
    assert len(restored.json()['turns']) == 4
    assert restored.json()['selected_usernames'] == ['c1']



def test_agent_conversation_management_is_account_scoped(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app.api import routes
    from app.config import account_paths

    cfg = {'data_dir': str(tmp_path / 'data'), 'media_dir': str(tmp_path / 'media'),
           'export_dir': str(tmp_path / 'exports')}
    monkeypatch.setattr(routes, 'load_config', lambda: cfg)
    monkeypatch.setattr(routes, 'get_account', lambda _cfg, folder: {'folder': folder})
    client = TestClient(routes.create_app(''))
    cid = conversations.new_conversation_id()
    for account, question in [('a', '查找报告'), ('b', '另一个账号的对话')]:
        store = conversations.ConversationStore(account_paths(cfg, account)['data'])
        store.append_exchange(cid, question, {'answer': '回答'}, selected_usernames=['c1', 'c2'])
    store_a = conversations.ConversationStore(account_paths(cfg, 'a')['data'])
    (store_a.root / 'corrupt-file.json').write_text('invalid', encoding='utf-8')
    params = {'account': 'a', 'conversation_id': cid}
    list_url, detail_url = '/api/agent/conversations', '/api/agent/conversation'
    listed = client.get(list_url, params={'account': 'a'}).json()['conversations']
    assert len(listed) == 1
    assert listed[0] == {'conversation_id': cid, 'title': '查找报告',
                         'selected_usernames': ['c1', 'c2'], 'message_count': 2,
                         'updated_at': listed[0]['updated_at']}
    assert client.patch(detail_url, params=params, json={'title': ' '}).status_code == 400
    response = client.patch(detail_url, params=params, json={'title': '  项目报告  '})
    assert response.json() == {'title': '项目报告'}
    detail = client.get(detail_url, params=params).json()
    assert detail['title'] == '项目报告'
    assert [turn['content'] for turn in detail['turns']] == ['查找报告', '回答']
    assert store_a.message_history(cid)[0]['content'] == '查找报告'
    assert client.delete(detail_url, params=params).status_code == 200
    assert client.delete(detail_url, params=params).status_code == 404
    assert client.patch(detail_url, params=params, json={'title': '新名称'}).status_code == 404
    assert client.delete(detail_url, params={**params, 'conversation_id': '../outside'}).status_code == 400
    assert client.get(list_url, params={'account': 'a'}).json() == {'conversations': []}
    other = client.get(detail_url, params={**params, 'account': 'b'}).json()
    assert other['title'] == '另一个账号的对话'


def test_tool_agent_replays_exact_previous_message_prefix(monkeypatch):
    monkeypatch.setattr(agent, 'resolve_model_status', lambda cfg: {
        'reachable': True, 'configured': True,
        'base_url': 'http://127.0.0.1:11434/v1', 'model': 'test-model', 'note': '',
    })
    history = [
        {'role': 'user', 'content': '用户问题：最近发的文件\n本轮可选聊天：[{"username":"c1"}]'},
        {'role': 'assistant', 'content': '', 'tool_calls': [{
            'id': 'old_call', 'type': 'function',
            'function': {'name': 'search_wechat_messages', 'arguments': '{}'},
        }]},
        {'role': 'tool', 'tool_call_id': 'old_call',
         'name': 'search_wechat_messages',
         'content': '{"status":"complete","matches":[]}'},
        {'role': 'assistant', 'content': '第一轮回答了 old.pdf。'},
    ]
    seen_messages = []

    def fake_complete(_settings, messages, tools=None, tool_choice=None):
        seen_messages.append([dict(row) for row in messages])
        if not any(row.get('role') == 'tool' and row.get('tool_call_id') == 'new_call'
                   for row in messages):
            return {
                'role': 'assistant', 'content': '',
                'tool_calls': [{
                    'id': 'new_call', 'type': 'function',
                    'function': {
                        'name': 'search_wechat_messages',
                        'arguments': json.dumps({
                            'chat_ids': ['c1'], 'kinds': ['file'], 'limit': 2,
                        }, ensure_ascii=False),
                    },
                }],
            }
        return {'role': 'assistant', 'content': '仅找到一个文件'}

    monkeypatch.setattr(agent, 'complete_chat', fake_complete)
    result = agent.answer_question(
        FakeStore(), [{'username': 'c1', 'name': '客户群'}],
        ['c1'], '第二个是什么', {}, history=history,
    )
    assert result['mode'] == 'llm'
    first_payload = seen_messages[0]
    assert first_payload[1:5] == history
    assert first_payload[5]['role'] == 'user'
    assert first_payload[5]['content'].startswith('用户问题：第二个是什么')
    assert [row['role'] for row in result['_transcript']] == [
        'user', 'assistant', 'tool', 'assistant']


def test_agent_page_and_remote_model_guard(monkeypatch):
    from fastapi.testclient import TestClient
    from app.api import routes
    cfg = {'agent_llm_base_url': '', 'agent_llm_model': ''}
    monkeypatch.setattr(routes, 'load_config', lambda: cfg)
    monkeypatch.setattr(routes, 'save_config', lambda value: None)
    client = TestClient(routes.create_app(''))
    assert client.get('/agent').status_code == 200
    bad = client.post('/api/agent/config', json={
        'base_url': 'https://api.example.com/v1', 'model': 'remote-model',
    })
    assert bad.status_code == 400
    assert '确认' in bad.json()['detail']
def test_deepseek_config_requires_consent_and_keeps_key_server_side(monkeypatch):
    from fastapi.testclient import TestClient
    from app.api import routes
    cfg = {'agent_llm_base_url': '', 'agent_llm_model': ''}
    monkeypatch.setattr(routes, 'load_config', lambda: cfg)
    monkeypatch.setattr(routes, 'save_config', lambda value: None)
    monkeypatch.setattr(routes.agent, 'resolve_model_status', lambda value: {
        'configured': True, 'reachable': True, 'provider': 'deepseek',
        'allow_remote': True, 'has_api_key': True, 'base_url': value['agent_llm_base_url'],
        'model': value['agent_llm_model'], 'models': ['deepseek-chat'], 'mode': 'llm',
        'note': 'DeepSeek 已连接', 'privacy': '聊天选段会发送到你确认的云端模型服务。',
    })
    client = TestClient(routes.create_app(''))
    response = client.post('/api/agent/config', json={
        'base_url': 'https://api.deepseek.com',
        'model': 'deepseek-chat',
        'api_key': 'sk-test-only',
        'allow_remote': True,
    })
    assert response.status_code == 200, response.text
    assert cfg['agent_llm_base_url'] == 'https://api.deepseek.com/v1'
    assert cfg['agent_llm_model'] == 'deepseek-chat'
    assert cfg['agent_llm_api_key'] == 'sk-test-only'
    assert 'api_key' not in response.json()

def test_deepseek_status_requires_opt_in_then_can_connect(monkeypatch):
    cfg = {
        'agent_llm_base_url': 'https://api.deepseek.com',
        'agent_llm_model': 'deepseek-chat',
        'agent_llm_api_key': 'sk-test-only',
        'agent_allow_remote': False,
    }
    blocked = agent.resolve_model_status(cfg)
    assert blocked['provider'] == 'deepseek'
    assert blocked['reachable'] is False
    assert '确认' in blocked['note']
    assert blocked['has_api_key'] is True

    cfg['agent_allow_remote'] = True
    monkeypatch.setattr(agent, 'probe_model', lambda *args, **kwargs: {
        'reachable': True, 'models': ['deepseek-chat'], 'error': '',
    })
    connected = agent.resolve_model_status(cfg)
    assert connected['reachable'] is True
    assert connected['provider'] == 'deepseek'
    assert connected['note'] == 'DeepSeek 已连接'


class AttachmentStore:
    def __init__(self, messages):
        self.messages_by_chat = {'c1': messages}

    def messages(self, username, limit=None, **kwargs):
        items = self.messages_by_chat.get(username, [])
        return items[-limit:] if limit else items


def _file_message(local_id, name, path, ts):
    return {
        'local_id': local_id,
        'ts': ts,
        'time': f'2026-01-01 10:{local_id:02d}:00',
        'sender': '客户',
        'kind': 'file',
        'text': name,
        'content': {'file_name': name, 'file_path': str(path)},
    }


def _image_message(local_id, path, ts, title='聊天图片'):
    return {
        'local_id': local_id,
        'ts': ts,
        'time': f'2026-01-01 11:{local_id:02d}:00',
        'sender': '客户',
        'kind': 'image',
        'text': '[图片]',
        'content': {'title': title},
        'media': str(path) if path else '',
    }


def _voice_message(local_id, path, ts):
    return {
        'local_id': local_id,
        'ts': ts,
        'time': '2026-01-01 12:00:00',
        'sender': '客户',
        'kind': 'voice',
        'text': '[语音 6s]',
        'content': {},
        'media': str(path) if path else '',
    }


def test_latest_file_query_excludes_location_transfer_and_chat_history(tmp_path):
    older = tmp_path / 'older.docx'
    latest = tmp_path / 'latest.xlsx'
    older.write_bytes(b'docx-test')
    latest.write_bytes(b'xlsx-test')
    messages = [
        _file_message(1, older.name, older, 100),
        _file_message(2, latest.name, latest, 200),
        {'local_id': 3, 'ts': 300, 'time': '2026-01-01 13:00:00',
         'sender': '客户', 'kind': 'location', 'text': '[位置] 东莞市',
         'content': {'title': '东莞市'}},
        {'local_id': 4, 'ts': 400, 'time': '2026-01-01 13:01:00',
         'sender': '客户', 'kind': 'transfer', 'text': '[转账] 36.90',
         'content': {'title': '转账'}},
        {'local_id': 5, 'ts': 500, 'time': '2026-01-01 13:02:00',
         'sender': '客户', 'kind': 'chat_history', 'text': '[聊天记录]',
         'content': {'records': [{'kind': 'voice', 'text': '[语音]'}]}},
    ]
    plan = agent.heuristic_plan('最近发的文件')
    assert plan['message_kinds'] == ['file']
    assert plan['strict_kinds'] is True

    bundle = agent.build_evidence(
        AttachmentStore(messages),
        [{'username': 'c1', 'name': '客户群'}],
        ['c1'], '最近发的文件', agent.AgentSettings(max_context_chars=120000),
        plan=plan,
    )
    assert [item['message']['kind'] for item in bundle['evidence']] == ['file']
    assert bundle['evidence'][0]['message']['local_id'] == 2
    assert [row['name'] for row in bundle['attachments']] == ['latest.xlsx']


def test_resume_attachments_rank_real_files_before_unrelated_media(tmp_path):
    resume = tmp_path / '黄冠皓 简历.pdf'
    resume.write_bytes(b'%PDF-test')
    other = tmp_path / '报价单.docx'
    other.write_bytes(b'docx-test')
    video = tmp_path / '旧视频.mp4'
    video.write_bytes(b'video-test')
    messages = [
        _file_message(1, resume.name, resume, 100),
        _file_message(2, other.name, other, 101),
        {
            'local_id': 3, 'ts': 102, 'time': '2026-01-01 12:00:00',
            'sender': '客户', 'kind': 'video', 'text': '[视频]',
            'media': str(video), 'content': {'title': '无关视频'},
        },
    ]
    bundle = agent.build_evidence(
        AttachmentStore(messages),
        [{'username': 'c1', 'name': '客户群'}],
        ['c1'], '把简历原件发给我', agent.AgentSettings(max_context_chars=120000),
    )
    assert bundle['attachments']
    first = bundle['attachments'][0]
    assert first['kind'] == 'file'
    assert first['name'] == resume.name
    assert first['path'] == str(resume)
    assert first['available'] is True
    assert first['evidence_id'].startswith('E')
    assert all(row['kind'] == 'file' for row in bundle['attachments'])


def test_image_attachments_prefer_available_original_and_keep_missing_state(tmp_path):
    available = tmp_path / 'available.jpg'
    available.write_bytes(b'image-test')
    messages = [
        _image_message(1, tmp_path / 'expired.jpg', 100, '过期图片'),
        _image_message(2, available, 101, '可用图片'),
        {
            'local_id': 3, 'ts': 102, 'time': '2026-01-01 12:00:00',
            'sender': '客户', 'kind': 'file', 'text': '无关.pdf',
            'content': {'file_name': '无关.pdf', 'file_path': str(tmp_path / 'unused.pdf')},
        },
    ]
    bundle = agent.build_evidence(
        AttachmentStore(messages),
        [{'username': 'c1', 'name': '客户群'}],
        ['c1'], '列出所有图片', agent.AgentSettings(max_context_chars=120000),
    )
    assert all(row['kind'] == 'image' for row in bundle['attachments'])
    assert bundle['attachments'][0]['name'] == '可用图片'
    assert bundle['attachments'][0]['available'] is True
    assert any(row['available'] is False and row['name'] == '过期图片' for row in bundle['attachments'])


def test_latest_image_query_returns_one_available_image(tmp_path):
    older = tmp_path / 'older.jpg'
    latest = tmp_path / 'latest.jpg'
    older.write_bytes(b'older')
    latest.write_bytes(b'latest')
    messages = [
        _image_message(1, older, 100, '旧图片'),
        _image_message(2, latest, 200, '最新图片'),
    ]
    bundle = agent.build_evidence(
        AttachmentStore(messages),
        [{'username': 'c1', 'name': '客户群'}],
        ['c1'], '发送最近一张图片给我', agent.AgentSettings(max_context_chars=120000),
    )
    assert len(bundle['attachments']) == 1
    assert bundle['attachments'][0]['name'] == '最新图片'
    assert bundle['attachments'][0]['available'] is True


def test_latest_voice_survives_media_heavy_evidence_window(tmp_path):
    voice = tmp_path / 'latest.wav'
    image = tmp_path / 'chat-image.jpg'
    voice.write_bytes(b'RIFF-test')
    image.write_bytes(b'image-test')
    messages = [_voice_message(1, voice, 100)]
    # 复现真实问题：大量可查看图片会拿到通用媒体加分，旧逻辑会把 120 条证据占满。
    messages += [_image_message(i, image, 100 + i) for i in range(2, 132)]
    bundle = agent.build_evidence(
        AttachmentStore(messages),
        [{'username': 'c1', 'name': '客户群'}],
        ['c1'], '最近的一条语音',
        agent.AgentSettings(max_evidence_items=120, max_context_chars=120000),
    )
    voices = [item for item in bundle['evidence']
              if item['message'].get('kind') == 'voice']
    assert len(voices) == 1, [(item['message'].get('kind'), item['score'])
                              for item in bundle['evidence']]
    assert len(bundle['attachments']) == 1, bundle['attachments']
    row = bundle['attachments'][0]
    assert row['kind'] == 'voice'
    assert row['path'] == str(voice)
    assert row['available'] is True
    assert attachment_content.has_attachment_intent('最近的一条语音') is True


def test_voice_query_prepares_cache_before_building_attachments(tmp_path, monkeypatch):
    class VoiceStore:
        media_dbs = [tmp_path / 'media_1.db']
        voices_dir = str(tmp_path / 'voices')

        def messages(self, username, limit=None, **kwargs):
            cached = sorted(Path(self.voices_dir).glob('*/*.wav'))
            return [{
                'local_id': 231,
                'ts': 1767225600,
                'time': '2026-12-20 20:26:22',
                'sender': '我',
                'kind': 'voice',
                'text': '[语音 6s]',
                'media': str(cached[0]) if cached else '',
                'content': {},
            }]

    def fake_prepare_voices(_media_dbs, voices_dir, **_kwargs):
        target = Path(voices_dir) / 'c1' / 'voice.wav'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b'RIFF-test')
        return {'total': 1, 'ok': 1, 'skipped': 0, 'failed': 0}

    monkeypatch.setattr(media, 'prepare_voices_inline', fake_prepare_voices)
    monkeypatch.setattr(agent, 'resolve_model_status', lambda cfg: {
        'reachable': False, 'configured': False, 'base_url': '', 'model': '',
        'note': '本地摘录模式',
    })
    result = agent.answer_question(
        VoiceStore(), [{'username': 'c1', 'name': '客户群'}],
        ['c1'], '最近一条语音', {},
    )
    assert result['attachments'], result
    voice = result['attachments'][0]
    assert voice['kind'] == 'voice'
    assert voice['available'] is True
    assert Path(voice['path']).is_file()
    assert any(citation['kind'] == 'voice' for citation in result['citations'])


def test_latest_video_query_returns_original_video(tmp_path):
    video = tmp_path / 'latest-original.mp4'
    playback = tmp_path / 'latest-h264.mp4'
    image = tmp_path / 'chat-image.jpg'
    video.write_bytes(b'video-original')
    playback.write_bytes(b'video-playback-copy')
    image.write_bytes(b'image-test')
    messages = [
        {'local_id': 1, 'ts': 100, 'time': '2026-01-01 10:00:00',
         'sender': '客户', 'kind': 'video', 'text': '[视频 2.1 MB]',
         'media': str(playback), 'original_media': str(video),
         'content': {'title': 'latest.mp4'}},
    ]
    messages += [_image_message(i, image, 200 + i) for i in range(2, 20)]
    bundle = agent.build_evidence(
        AttachmentStore(messages),
        [{'username': 'c1', 'name': '客户群'}],
        ['c1'], '发送最近一条视频', agent.AgentSettings(max_context_chars=120000),
    )
    assert len(bundle['attachments']) == 1, bundle['attachments']
    video_row = bundle['attachments'][0]
    assert video_row['kind'] == 'video'
    assert video_row['path'] == str(video)
    assert video_row['path'] != str(playback)
    assert video_row['available'] is True
    assert attachment_content.has_attachment_intent('最近一条视频') is True


def test_sticker_query_returns_original_as_image(tmp_path):
    sticker = tmp_path / 'sticker.gif'
    sticker.write_bytes(b'GIF89a')
    messages = [{
        'local_id': 1, 'ts': 100, 'time': '2026-01-01 10:00:00',
        'sender': '客户', 'kind': 'sticker', 'text': '[表情]',
        'media': str(sticker), 'content': {'title': '表情包'},
    }]
    bundle = agent.build_evidence(
        AttachmentStore(messages),
        [{'username': 'c1', 'name': '客户群'}],
        ['c1'], '最近一个表情', agent.AgentSettings(max_context_chars=120000),
    )
    assert bundle['attachments']
    row = bundle['attachments'][0]
    assert row['kind'] == 'image'
    assert row['path'] == str(sticker)
    assert row['available'] is True


def test_link_query_returns_original_url(tmp_path):
    url = 'https://example.com/article?id=42'
    messages = [{
        'local_id': 1, 'ts': 100, 'time': '2026-01-01 10:00:00',
        'sender': '客户', 'kind': 'link', 'text': '文章链接',
        'media': '', 'content': {'title': '文章', 'url': url},
    }]
    bundle = agent.build_evidence(
        AttachmentStore(messages),
        [{'username': 'c1', 'name': '客户群'}],
        ['c1'], '最近一个链接', agent.AgentSettings(max_context_chars=120000),
    )
    assert bundle['attachments']
    row = bundle['attachments'][0]
    assert row['kind'] == 'link'
    assert row['url'] == url
    assert row['available'] is True


def test_nested_merged_record_video_returns_original(tmp_path):
    video = tmp_path / 'forwarded.mp4'
    video.write_bytes(b'forwarded-video')
    messages = [{
        'local_id': 9, 'ts': 100, 'time': '2026-01-01 10:00:00',
        'sender': '客户', 'kind': 'chat_history', 'text': '[聊天记录] 1条视频',
        'media': '', 'content': {'records': [{
            'kind': 'video', 'text': '[视频 3.2 MB]', 'title': '转发的视频',
            'sender': '朋友', 'time': '2025-12-31 20:00:00',
            'media': str(video), 'poster': '',
        }]},
    }]
    bundle = agent.build_evidence(
        AttachmentStore(messages),
        [{'username': 'c1', 'name': '客户群'}],
        ['c1'], '最近一条视频', agent.AgentSettings(max_context_chars=120000),
    )
    assert bundle['attachments'], bundle
    row = bundle['attachments'][0]
    assert row['kind'] == 'video'
    assert row['path'] == str(video)
    assert row['available'] is True
    assert row['sender'] == '朋友'


def test_attachment_answer_removes_false_send_limitation():
    answer = '最近图片是 [E1]。\n说明：我无法直接发送图片文件，只能提供该图片的附件标识，请按此标识打开原图。'
    corrected = agent._correct_attachment_answer(
        answer,
        [{'kind': 'image', 'available': True, 'name': 'latest.jpg'}],
        '发送最近发的图片给我',
    )
    assert '无法直接发送' not in corrected
    assert '只能提供' not in corrected
    assert '已直接显示在回答下方' in corrected


def test_extract_pdf_and_docx_text(tmp_path):
    from docx import Document
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    pdf_path = tmp_path / 'resume.pdf'
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject({
        NameObject('/Type'): NameObject('/Font'),
        NameObject('/Subtype'): NameObject('/Type1'),
        NameObject('/BaseFont'): NameObject('/Helvetica'),
    })
    page[NameObject('/Resources')] = DictionaryObject({
        NameObject('/Font'): DictionaryObject({
            NameObject('/F1'): writer._add_object(font),
        }),
    })
    content = DecodedStreamObject()
    content.set_data(b'BT /F1 12 Tf 72 720 Td (Resume Alice) Tj ET')
    page[NameObject('/Contents')] = writer._add_object(content)
    with pdf_path.open('wb') as handle:
        writer.write(handle)
    assert 'Resume Alice' in attachment_content.extract_document_text(str(pdf_path))

    docx_path = tmp_path / 'resume.docx'
    document = Document()
    document.add_paragraph('项目经历：单细胞分析')
    document.save(docx_path)
    assert '单细胞分析' in attachment_content.extract_document_text(str(docx_path))


def test_ocr_image_reads_result_rows(tmp_path, monkeypatch):
    image = tmp_path / 'image.jpg'
    image.write_bytes(b'image-test')

    class FakeOcr:
        def __call__(self, path):
            assert path == str(image)
            return [[[[0, 0], [1, 0], [1, 1], [0, 1]], '图片中的文字', 0.99]], None

    monkeypatch.setattr(attachment_content, '_ocr_engine', lambda: FakeOcr())
    assert attachment_content.ocr_image(str(image)) == '图片中的文字'


def test_file_endpoint_allows_video_under_wechat_account(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app.api import routes

    root = tmp_path / 'xwechat_files'
    account = root / 'wxid_demo_1234'
    video_dir = account / 'msg' / 'video'
    video_dir.mkdir(parents=True)
    (account / 'db_storage').mkdir()
    video = video_dir / 'clip.mp4'
    video.write_bytes(b'video-test')
    cfg = {
        'wechat_root': str(root),
        'media_dir': str(tmp_path / 'media'),
        'export_dir': str(tmp_path / 'exports'),
        'data_dir': str(tmp_path / 'data'),
    }
    monkeypatch.setattr(routes, 'load_config', lambda: cfg)
    client = TestClient(routes.create_app(''))
    response = client.get('/api/file', params={'path': str(video)})
    assert response.status_code == 200, response.text
    assert response.content == b'video-test'


def test_agent_account_prepare_extracts_keys_and_prepares_chat_data(tmp_path, monkeypatch):
    import time
    from fastapi.testclient import TestClient
    from app.api import routes

    account_dir = tmp_path / 'wechat' / 'wxid_demo_1234'
    (account_dir / 'db_storage').mkdir(parents=True)
    acc = {
        'folder': 'wxid_demo_1234',
        'username': 'wxid_demo_1234',
        'base_dir': str(account_dir),
        'db_dir': str(account_dir / 'db_storage'),
    }
    cfg = {
        'wechat_root': str(tmp_path / 'wechat'),
        'data_dir': str(tmp_path / 'data'),
        'media_dir': str(tmp_path / 'media'),
        'export_dir': str(tmp_path / 'exports'),
        'ffmpeg': 'ffmpeg',
    }
    rels = ['session/session.db', 'contact/contact.db',
            'message/message_0.db', 'message/media_0.db']
    fake_keys = {rel: {'enc_key': '00' * 32, 'salt': '11' * 16} for rel in rels}

    monkeypatch.setattr(routes, 'load_config', lambda: cfg)
    monkeypatch.setattr(routes, 'get_account', lambda value, folder: acc)
    monkeypatch.setattr(routes.keys, 'extract_keys', lambda *args, **kwargs: (fake_keys, {'mode': 'test'}))
    monkeypatch.setattr(routes.decrypt, 'chat_db_rels', lambda value: rels)

    def fake_decrypt(_db_dir, out_dir, _keys, **kwargs):
        for rel in rels:
            target = Path(out_dir) / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b'SQLite format 3\x00')
        kwargs['progress'](1.0, '测试数据准备完成')
        return {'ok': len(rels), 'failed': 0, 'skipped': 0, 'total': len(rels),
                'results': [{'rel': rel, 'status': 'ok'} for rel in rels]}

    monkeypatch.setattr(routes.decrypt, 'decrypt_all', fake_decrypt)
    client = TestClient(routes.create_app(''))
    response = client.post('/api/agent/prepare-account', json={'account': acc['folder']})
    assert response.status_code == 200, response.text
    job_id = response.json()['job']
    job = None
    deadline = time.time() + 3
    while time.time() < deadline:
        job = client.get(f'/api/jobs/{job_id}').json()
        if job['status'] != 'running':
            break
        time.sleep(0.02)
    assert job is not None and job['status'] == 'done', job
    assert job['result']['account']['messages_ready'] is True
    assert job['result']['account']['core_ready'] is True
    keys_file = Path(cfg['data_dir']) / acc['folder'] / 'keys.json'
    assert keys_file.exists()


def test_agent_account_prepare_can_use_saved_keys_when_wechat_is_closed(tmp_path, monkeypatch):
    import time
    from fastapi.testclient import TestClient
    from app.api import routes

    account_dir = tmp_path / 'wechat' / 'wxid_demo_1234'
    (account_dir / 'db_storage').mkdir(parents=True)
    acc = {
        'folder': 'wxid_demo_1234',
        'username': 'wxid_demo_1234',
        'base_dir': str(account_dir),
        'db_dir': str(account_dir / 'db_storage'),
    }
    cfg = {
        'wechat_root': str(tmp_path / 'wechat'),
        'data_dir': str(tmp_path / 'data'),
        'media_dir': str(tmp_path / 'media'),
        'export_dir': str(tmp_path / 'exports'),
        'ffmpeg': 'ffmpeg',
    }
    rels = ['session/session.db', 'contact/contact.db',
            'message/message_0.db', 'message/media_0.db']
    fake_keys = {rel: {'enc_key': '00' * 32, 'salt': '11' * 16} for rel in rels}
    data_dir = Path(cfg['data_dir']) / acc['folder']
    data_dir.mkdir(parents=True)
    (data_dir / 'keys.json').write_text(
        __import__('json').dumps({'meta': {}, 'keys': fake_keys}), encoding='utf-8')

    monkeypatch.setattr(routes, 'load_config', lambda: cfg)
    monkeypatch.setattr(routes, 'get_account', lambda value, folder: acc)
    monkeypatch.setattr(routes.keys, 'extract_keys',
                        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError('微信未运行')))
    monkeypatch.setattr(routes.decrypt, 'chat_db_rels', lambda value: rels)

    def fake_decrypt(_db_dir, out_dir, _keys, **kwargs):
        for rel in rels:
            target = Path(out_dir) / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b'SQLite format 3\x00')
        kwargs['progress'](1.0, '使用已保存密钥完成')
        return {'ok': 0, 'failed': 0, 'skipped': len(rels), 'total': len(rels),
                'results': [{'rel': rel, 'status': 'skipped'} for rel in rels]}

    monkeypatch.setattr(routes.decrypt, 'decrypt_all', fake_decrypt)
    client = TestClient(routes.create_app(''))
    response = client.post('/api/agent/prepare-account', json={'account': acc['folder']})
    job_id = response.json()['job']
    job = None
    deadline = time.time() + 3
    while time.time() < deadline:
        job = client.get(f'/api/jobs/{job_id}').json()
        if job['status'] != 'running':
            break
        time.sleep(0.02)
    assert job is not None and job['status'] == 'done', job
    assert job['result']['used_saved_keys'] is True


def test_conversation_restores_full_selected_scope_not_tool_subset(tmp_path):
    store = conversations.ConversationStore(str(tmp_path))
    cid = conversations.new_conversation_id()
    result = {'answer': 'ok', '_transcript': [
        {'role': 'user', 'content': '用户问题：查图片\n本轮可选聊天：[{"chat_id":"c1"},{"chat_id":"c2"}]\n请先调用工具'},
        {'role': 'tool', 'content': '{"scope":{"chat_ids":["c1"]}}'},
        {'role': 'assistant', 'content': 'ok'},
    ]}
    store.append_exchange(cid, '查图片', result)
    assert store.public(cid)['selected_usernames'] == ['c1', 'c2']
    store.append_exchange(cid, '新问题', {'answer': 'ok'}, selected_usernames=['c3', 'c3'])
    assert store.public(cid)['selected_usernames'] == ['c3']
    store.append_exchange(cid, '新问题', {'answer': 'ok'}, selected_usernames=[])
    assert store.public(cid)['selected_usernames'] == []
    assert store.public(conversations.new_conversation_id())['selected_usernames'] == []
