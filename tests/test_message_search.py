"""Exact-search regressions with synthetic, already-readable SQLite shards only."""
import hashlib
import json
import sqlite3

import pytest

from app.core import agent
from app.core.export import ChatStore
from app.core.message_search import SearchError, search_messages


CHATS = ['alpha@chatroom', 'beta']


def write_shard(path, tables, senders=('wxid_other', 'wxid_owner'), with_sort=True):
    path.parent.mkdir(exist_ok=True)
    with sqlite3.connect(path) as db:
        db.execute('create table Name2Id(user_name text)')
        db.executemany('insert into Name2Id values (?)', [(s,) for s in senders])
        for chat, rows in tables.items():
            name = 'Msg_' + hashlib.md5(chat.encode()).hexdigest()
            sort_col = ', sort_seq integer' if with_sort else ''
            db.execute(f'create table {name}(local_id integer primary key, local_type integer, '
                       f'real_sender_id integer, create_time integer, message_content text, '
                       f'packed_info_data blob{sort_col})')
            cols = 'local_id, local_type, real_sender_id, create_time, message_content'
            if with_sort:
                cols += ', sort_seq'
            db.executemany(f'insert into {name}({cols}) values ({"?," * (4 + with_sort)}?)',
                           [row if with_sort else row[:-1] for row in rows])


def never(*args, **kwargs):
    pytest.fail('legacy or attachment path must not run for exact search')


@pytest.fixture
def store(tmp_path, monkeypatch):
    ftype = (6 << 32) + 49
    file_xml = '<msg><appmsg><type>6</type><title>Q1 &amp; Q2.PDF</title></appmsg></msg>'
    write_shard(tmp_path / 'message' / 'message_0.db', {
        CHATS[0]: [
            (1, 1, 1, 10, 'wxid_other:\nold needle  A', 0),
            (2, 1, 2, 20, 'needle other terms', 0),
            (3, ftype, 2, 30, file_xml, 0),
            (4, 3, 2, 40, '<msg><img md5="needle"/></msg>', 0),
            (5, 1, 2, 25, 'Q1 & Q2.PDF', 0),
        ],
    }, with_sort=False)
    write_shard(tmp_path / 'message' / 'message_1.db', {
        CHATS[0]: [(1, 1, 1, 20, 'needle owner A', 0)] + [
            (i, 1, 2, i + 100, 'newer unrelated noise', i) for i in range(6, 506)
        ],
        CHATS[1]: [(1, 1, 2, 20, 'needle in beta', 0)],
        'outside': [(1, 1, 1, 20, 'needle outside', 0)],
    }, senders=('wxid_owner', 'wxid_other'))
    result = ChatStore(tmp_path, my_wxid='wxid_owner')
    for name in ('_parse', '_find_attachment', '_find_image_info', '_find_voice',
                 'file_index', 'video_index', 'messages'):
        monkeypatch.setattr(result, name, never)
    return result


def test_filter_precedes_limit_across_all_chats_and_shards(store):
    result = search_messages(store, CHATS, {'limit': 1, 'text': {'terms': ['old needle  A']}})
    assert result['status'] == 'complete'
    assert [m['body'] for m in result['matches']] == [['old needle  A']]
    assert result['messages_loaded'] == {CHATS[0]: 506, CHATS[1]: 1}
    assert result['scope']['chat_ids'] == CHATS
    assert result['next_cursor'] is None
    for term in ('old needle A', 'OLD needle', 'wxid_other:', '[图片]', 'MD5'):
        assert not search_messages(store, CHATS, {'text': {'terms': [term]}})['matches']
    subset = search_messages(store, CHATS, {'chat_ids': [CHATS[1]], 'text': {'terms': ['needle']}})
    assert subset['scope']['chat_ids'] == [CHATS[1]]
    assert [m['chat_id'] for m in subset['matches']] == [CHATS[1]]
    assert len(search_messages(store, CHATS, {})['matches']) == 20


def test_sender_date_literal_and_filename_filters(store):
    page = search_messages(store, CHATS, {
        'sender_ids': ['self'], 'time': {'from': '1970-01-01T08:00:20+08:00',
                                        'to': '1970-01-01T00:00:21Z'},
        'kinds': ['text'], 'text': {'terms': ['needle', 'A']},
    })
    assert [m['body'] for m in page['matches']] == [['needle owner A']]
    assert page['scope']['sender_ids'] == ['wxid_owner']
    assert not search_messages(store, CHATS, {'sender_ids': ['我']})['matches']
    assert not search_messages(store, CHATS, {
        'time': {'to': '1970-01-01T00:00:10Z'}, 'text': {'terms': ['needle']},
    })['matches']
    assert len(search_messages(store, CHATS, {
        'time': {'to': '1970-01-01T00:00:10.0000000001Z'}, 'text': {'terms': ['needle']},
    })['matches']) == 1
    assert not search_messages(store, CHATS, {
        'kinds': ['image', 'file'], 'text': {'terms': ['Q1', 'needle'], 'match': 'any'},
    })['matches']  # no XML metadata, placeholders or filenames in body
    rows = search_messages(store, CHATS, {
        'text': {'terms': ['Q1', 'needle', 'Q2.PDF'], 'match': 'any',
                 'fields': ['body', 'filename']},
    })['matches']
    assert rows[0]['filename'] == ['Q1 & Q2.PDF']
    assert rows[0]['matched'] == [{'term': t, 'fields': ['filename']} for t in ('Q1', 'Q2.PDF')]
    assert rows[1]['matched'] == [{'term': t, 'fields': ['body']} for t in ('Q1', 'Q2.PDF')]


class ExactRowsStore:
    """Minimal synthetic store with no real chat or attachment access."""

    data_dir = 'synthetic-data'
    my_wxid = 'wxid_owner'

    def __init__(self, rows):
        self.rows = rows

    def iter_exact_messages(self, chat_ids, _on_error, **_bounds):
        for row in self.rows:
            if row['chat_id'] in chat_ids:
                yield dict(row)


def grouped_store():
    rows = [
        {'chat_id': CHATS[0], 'shard': 'synthetic.db', 'local_id': i,
         'ts': 100 + i, 'sort_seq': i, 'kind': 'image',
         'sender_wxid': 'wxid_other', 'sender': '客户',
         'body': ['needle image'], 'filename': []}
        for i in range(25)
    ]
    rows.extend([
        {'chat_id': CHATS[0], 'shard': 'synthetic.db', 'local_id': 101,
         'ts': 90, 'sort_seq': 0, 'kind': 'transfer',
         'sender_wxid': 'wxid_other', 'sender': '客户',
         'body': ['needle transfer'], 'filename': []},
        {'chat_id': CHATS[0], 'shard': 'synthetic.db', 'local_id': 102,
         'ts': 80, 'sort_seq': 0, 'kind': 'video',
         'sender_wxid': 'wxid_other', 'sender': '客户',
         'body': ['needle video'], 'filename': []},
        {'chat_id': CHATS[0], 'shard': 'synthetic.db', 'local_id': 103,
         'ts': 70, 'sort_seq': 0, 'kind': 'sticker',
         'sender_wxid': 'wxid_other', 'sender': '客户',
         'body': ['needle sticker'], 'filename': []},
    ])
    return ExactRowsStore(rows)


def test_group_by_kind_returns_each_requested_kind_without_image_crowding():
    store = grouped_store()
    kinds = ['transfer', 'image', 'video', 'sticker', 'file']
    page = search_messages(store, [CHATS[0]], {
        'kinds': kinds, 'group_by': 'kind', 'limit_per_group': 1,
        'text': {'terms': ['needle']},
    })

    assert page['status'] == 'complete'
    assert page['scope']['group_by'] == 'kind'
    assert page['limit_per_group'] == 1
    assert page['next_cursor'] is None
    assert list(page['groups']) == kinds
    assert [row['kind'] for row in page['matches']] == kinds[:-1]
    assert page['groups']['transfer']['matches'][0]['body'] == ['needle transfer']
    assert page['groups']['image']['matches'][0]['ts'] == 124
    assert page['groups']['video']['matches'][0]['body'] == ['needle video']
    assert page['groups']['sticker']['matches'][0]['body'] == ['needle sticker']
    assert page['groups']['file'] == {'matches': [], 'next_cursor': None}
    assert all(group['next_cursor'] is None for group in page['groups'].values())
    assert page['messages_loaded'] == {CHATS[0]: len(store.rows)}


def test_group_by_kind_oldest_and_limit_per_group_are_independent():
    store = grouped_store()
    page = search_messages(store, [CHATS[0]], {
        'kinds': ['image', 'video', 'transfer'],
        'group_by': 'kind', 'limit_per_group': 2, 'sort': 'oldest',
    })

    assert [row['ts'] for row in page['groups']['image']['matches']] == [100, 101]
    assert [row['ts'] for row in page['groups']['video']['matches']] == [80]
    assert [row['ts'] for row in page['groups']['transfer']['matches']] == [90]
    assert [row['kind'] for row in page['matches']] == [
        'image', 'image', 'video', 'transfer']


def test_global_limit_keeps_legacy_shape_and_behavior():
    page = search_messages(grouped_store(), [CHATS[0]], {
        'kinds': ['image', 'transfer'], 'limit': 3,
    })

    assert 'groups' not in page
    assert 'limit_per_group' not in page
    assert [row['kind'] for row in page['matches']] == ['image', 'image', 'image']


@pytest.mark.parametrize('args', [
    None, [], {'scope': 'all'}, {'chat_ids': []}, {'chat_ids': ['outside']},
    {'chat_ids': [CHATS[0], 'outside']}, {'chat_ids': CHATS[0]}, {'chat_ids': [True]},
    {'sender_ids': []}, {'sender_ids': [None]}, {'kinds': ['pdf']}, {'kinds': 'file'},
    {'text': []}, {'text': {}}, {'text': {'terms': []}}, {'text': {'terms': [' ']}},
    {'text': {'terms': [5]}}, {'text': {'terms': 'needle'}}, {'text': {'terms': ['']}},
    {'text': {'terms': ['x'], 'match': []}}, {'text': {'terms': ['x'], 'fields': []}},
    {'text': {'terms': ['x'], 'fields': ['ocr']}}, {'text': {'terms': ['x'], 'extra': 0}},
    {'time': None}, {'time': {'since': '1970-01-01'}},
    {'time': {'from': '1970-01-01T00:00:10'}}, {'time': {'from': '1970-01-01T00:00:00+08:60'}},
    {'time': {'from': '1970-02-30T00:00:00Z'}},
    {'time': {'from': '1970-01-01T08:00:10+08:00', 'to': '1970-01-01T00:00:10Z'}},
    {'time': {'from': '1970-01-01T00:00:10.1Z', 'to': '1970-01-01T00:00:10.09Z'}},
    {'limit': True}, {'limit': 20.0}, {'limit': 0}, {'limit': 101}, {'sort': None},
    {'group_by': 'sender', 'kinds': ['image']}, {'group_by': 'kind'},
    {'limit_per_group': 0}, {'limit_per_group': 21}, {'limit_per_group': True},
    {'group_by': 'kind', 'kinds': ['image'], 'limit_per_group': 0},
    {'group_by': 'kind', 'kinds': ['image'], 'limit_per_group': 21},
    {'group_by': 'kind', 'kinds': ['image'], 'limit_per_group': True},
    {'group_by': 'kind', 'kinds': ['image'], 'limit_per_group': 1.0},
    {'group_by': 'kind', 'kinds': ['image'], 'cursor': 'bogus'},
    {'group_by': 'kind', 'kinds': ['image'], 'cursor': None},
    {'cursor': ''}, {'cursor': 'bogus'}, {'cursor': None},
])
def test_invalid_arguments_rejected_before_any_read(store, monkeypatch, args):
    monkeypatch.setattr(store, 'iter_exact_messages', never)
    with pytest.raises(SearchError):
        search_messages(store, CHATS, args)


def test_group_by_kind_rejects_cursor_explicitly(store, monkeypatch):
    monkeypatch.setattr(store, 'iter_exact_messages', never)
    with pytest.raises(SearchError, match='cursor is not supported'):
        search_messages(store, CHATS, {
            'kinds': ['image'], 'group_by': 'kind', 'cursor': 'bogus',
        })


def test_unknown_self_and_empty_selection(store):
    with pytest.raises(SearchError):
        search_messages(store, [], {})
    store.my_wxid = ''
    with pytest.raises(SearchError, match='self'):
        search_messages(store, CHATS, {'sender_ids': ['self']})


@pytest.mark.parametrize('sort', ['newest', 'oldest'])
def test_stable_pagination_for_same_timestamp_same_local_ids(store, sort):
    query = {'sort': sort, 'text': {'terms': ['needle']}}
    expected = search_messages(store, CHATS, query)['matches']
    assert len(expected) == 4
    assert len({m['message_id'] for m in expected}) == 4
    assert sum(m['local_id'] == 1 and m['ts'] == 20 for m in expected) == 2
    page = search_messages(store, CHATS, {**query, 'limit': 1})
    cursor = page['next_cursor']
    for change in ({'chat_ids': [CHATS[0]]}, {'sender_ids': ['self']}, {'kinds': ['text']},
                   {'time': {'to': '1970-02-01T00:00:00Z'}}, {'text': {'terms': ['old']}},
                   {'sort': 'oldest' if sort == 'newest' else 'newest'}, {'cursor': cursor[:-1]}):
        with pytest.raises(SearchError, match='cursor'):
            search_messages(store, CHATS, {**query, 'cursor': cursor, **change})
    actual = page['matches'][:]
    while page['next_cursor']:
        page = search_messages(store, CHATS[::-1], {**query, 'limit': 2, 'cursor': page['next_cursor']})
        actual += page['matches']
    assert actual == expected


def test_partial_status_and_cursor_are_independent(store, tmp_path):
    broken = tmp_path / 'message' / 'message_2.db'
    broken.write_text('not a sqlite database')
    missing = tmp_path / 'message' / 'message_3.db'
    bad_schema = tmp_path / 'message' / 'message_4.db'
    with sqlite3.connect(bad_schema) as db:
        name = 'Msg_' + hashlib.md5(CHATS[0].encode()).hexdigest()
        db.execute('create table Name2Id(user_name text)')
        db.execute(f'create table {name}(wrong_column text)')
    store.message_dbs += [str(p) for p in (broken, missing, bad_schema)]
    query = {'text': {'terms': ['needle']}}
    first = search_messages(store, CHATS, {**query, 'limit': 1})
    assert first['status'] == 'partial'
    assert first['failed_shards'] == [p.name for p in (broken, missing, bad_schema)]
    assert not missing.exists()
    second = search_messages(store, CHATS, {**query, 'cursor': first['next_cursor']})
    assert second['status'] == 'partial'
    assert len(second['matches']) == 3
    assert second['next_cursor'] is None


def call(index, arguments):
    return {'type': 'function', 'id': f'call_{index}', 'function': {
        'name': 'search_wechat_messages', 'arguments': arguments,
    }}


def online(monkeypatch, model):
    monkeypatch.setattr(agent, 'resolve_model_status', lambda _: {'reachable': True})
    monkeypatch.setattr(agent, 'complete_chat', model)
    monkeypatch.setattr(agent, 'build_evidence', never)
    monkeypatch.setattr(agent, '_prepare_voice_evidence', never)



def test_voice_transcription_tool_is_exact_and_cached(tmp_path, monkeypatch):
    from app.core import attachment_content
    from app.core.agent import _transcribe_voice_tool
    voice = tmp_path / 'voice.wav'; voice.write_bytes(b'WAV')
    class Store:
        data_dir = str(tmp_path / 'data')
        def resolve_exact_media(self, row, ref):
            return {'kind': 'voice', 'media': str(voice), 'content': {}}
    row = {'message_id': 'm_' + 'a' * 64, 'kind': 'voice', 'chat_id': 'c1', 'local_id': 1,
           'ts': 1, 'sender': 'me', 'chat_name': 'c1', 'time': '1970-01-01T00:00:01Z'}
    monkeypatch.setattr(attachment_content, 'attachment_meta', lambda message: {
        'path': str(voice), 'available': True, 'kind': 'voice'})
    monkeypatch.setenv('ASSEMBLYAI_API_KEY', 'key')
    calls = []
    class Asr:
        @staticmethod
        def inspect_wav(path): return {'duration_seconds': 1}
        @staticmethod
        def transcribe_wav(path, api_key): calls.append(('asr', str(path), api_key)); return {'text': '原文', 'confidence': .9}
        @staticmethod
        def correct_with_llm(transcript, cfg): return {'corrected_text': '校正', 'meaning': '含义', 'uncertainties': []}
        @staticmethod
        def build_result(path, info, transcript, correction, error): return {
            'transcription': {'text': transcript['text'], 'confidence': transcript['confidence']},
            'llm': correction, 'llm_error': error}
    monkeypatch.setitem(__import__('sys').modules, 'asr_correct', Asr)
    first = _transcribe_voice_tool(Store(), row, ('shard', 0), {})
    second = _transcribe_voice_tool(Store(), row, ('shard', 0), {})
    assert first['text'] == '原文' and first['corrected_text'] == '校正' and first['cached'] is False
    assert second['cached'] is True and len(calls) == 1


def test_image_ocr_and_file_reader_are_exact_and_cached(tmp_path, monkeypatch):
    from app.core import attachment_content
    from app.core.agent import _analyze_image_tool, _read_file_tool
    image = tmp_path / 'shot.png'; image.write_bytes(b'image')
    document = tmp_path / 'note.txt'; document.write_text('文件正文内容', encoding='utf-8')
    class Store:
        data_dir = str(tmp_path / 'data')
        def resolve_exact_media(self, row, ref):
            return {'kind': row['kind'], 'media': str(image), 'content': {}} if row['kind'] == 'image' else None
        def _find_attachment(self, name, size, ts): return document
    monkeypatch.setattr(attachment_content, 'ocr_image', lambda path: '图片中的文字')
    image_row = {'message_id': 'm_' + 'b' * 64, 'kind': 'image', 'chat_id': 'c1', 'local_id': 2, 'ts': 2, 'chat_name': 'c1', 'sender': 'me', 'time': '1970-01-01T00:00:02Z'}
    file_row = {'message_id': 'm_' + 'c' * 64, 'kind': 'file', 'chat_id': 'c1', 'local_id': 3, 'ts': 3, 'chat_name': 'c1', 'sender': 'me', 'time': '1970-01-01T00:00:03Z', 'filename': ['note.txt']}
    first = _analyze_image_tool(Store(), image_row, ('s', 0))
    second = _analyze_image_tool(Store(), image_row, ('s', 0))
    text = _read_file_tool(Store(), file_row, None, 12000)
    assert first['text'] == '图片中的文字' and not first['cached'] and second['cached']
    assert text['text'] == '文件正文内容' and text['status'] == 'complete'
    assert (tmp_path / 'data' / 'content' / f"{image_row['message_id']}.ocr.json").exists()
    assert (tmp_path / 'data' / 'content' / f"{file_row['message_id']}.text.json").exists()

def test_multi_tool_batch_citations_and_hard_cap(store, monkeypatch):
    seen = []

    def model(_settings, messages, tools, tool_choice):
        seen.append(tool_choice)
        if len(seen) == 1:
            assert 'chat_id' in messages[-1]['content']
            assert 'needs_original' not in tools[0]['function']['parameters']['properties']
            queries = [
                {'chat_ids': [CHATS[0]], 'text': {'terms': ['needle']}},
                {'text': {'terms': ['needle']}},
                {},
            ]
            return {'role': 'assistant', 'tool_calls': [call(i, q) for i, q in enumerate(queries)]}
        replies = [json.loads(m['content']) for m in messages if m['role'] == 'tool']
        assert len(replies) == 3 and 'limit reached' in replies[2]['error']
        assert len(replies[0]['matches']) == 3 and len(replies[1]['matches']) == 4
        assert replies[0]['matches'][0]['kind'] == 'text'  # question does not override kinds
        return {'role': 'assistant', 'content': 'ok', 'tool_calls': [call(4, {})]}

    online(monkeypatch, model)
    result = agent.answer_question(store, [], CHATS, '最近一个文件', {})
    assert seen[-1] == 'none'
    assert len(result['searches']) == 2 and len(result['citations']) == 4
    exposed = {m['message_id'] for page in result['searches'] for m in page['matches']}
    assert exposed == {c['evidence_id'] for c in result['citations']}
    assert result['attachments'] == []


def test_invalid_attempts_consume_budget_and_never_fall_back(store, monkeypatch):
    choices = []

    def model(_settings, messages, tools, tool_choice):
        choices.append(tool_choice)
        if len(choices) == 1:
            return {'role': 'assistant', 'tool_calls': [call(0, '{'),
                    call(1, '{"text":{"terms":["x"],"terms":["y"]}}'), call(2, {})]}
        assert [json.loads(m['content'])['error'] for m in messages if m['role'] == 'tool'] == [
            'invalid JSON tool arguments', 'duplicate tool argument key',
            'tool execution limit reached (2 attempts)',
        ]
        return {'role': 'assistant', 'content': 'not a grounded answer'}

    online(monkeypatch, model)
    monkeypatch.setattr(store, 'iter_exact_messages', never)
    with pytest.raises(agent.AgentError, match='duplicate tool argument key'):
        agent.answer_question(store, [], CHATS, 'needle', {})
    assert len(choices) == 2 and choices[-1] == 'none'


def test_retry_uses_exact_search_across_tool_rounds(store, monkeypatch):
    choices = []

    def model(_settings, messages, tools, tool_choice):
        choices.append(tool_choice)
        if len(choices) == 1:
            return {'role': 'assistant', 'tool_calls': [call(0, {'chat_ids': ['outside']})]}
        if len(choices) == 2:
            assert 'error' in json.loads(messages[-1]['content'])
            return {'role': 'assistant', 'tool_calls': [call(1, {'limit': 1})]}
        row = json.loads(messages[-1]['content'])['matches'][0]
        return {'role': 'assistant', 'content': f"[{row['message_id']}]"}

    online(monkeypatch, model)
    result = agent.answer_question(store, [], CHATS, 'test', {})
    assert choices[1:] == ['auto', 'none']
    assert len(result['searches']) == len(result['citations']) == 1


def test_connection_loss_after_validation_error_does_not_fall_back(store, monkeypatch):
    def model(_settings, messages, tools, tool_choice):
        if tool_choice == 'auto':
            raise agent.ModelUnavailable('connection lost')
        return {'role': 'assistant', 'tool_calls': [call(0, {'limit': -1})]}

    online(monkeypatch, model)
    with pytest.raises(agent.AgentError, match='limit must be an integer'):
        agent.answer_question(store, [], CHATS, 'test', {})


def make_exact_file_store(tmp_path, message_files, disk_files=()):
    data_dir = tmp_path / 'account'
    file_dir = tmp_path / 'file'
    attach_dir = tmp_path / 'attach'
    file_dir.mkdir()
    attach_dir.mkdir()
    paths = {}
    for name, payload in disk_files:
        path = file_dir / '2026-01' / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(payload)
        paths[name] = path
    ftype = (6 << 32) + 49
    rows = []
    for index, name in enumerate(message_files, 1):
        xml = f'<msg><appmsg><type>6</type><title>{name}</title></appmsg></msg>'
        rows.append((index, ftype, 1, 1767225600 + index, xml, 0))
    data_dir.mkdir(parents=True, exist_ok=True)
    write_shard(data_dir / 'message' / 'message_0.db', {CHATS[0]: rows})
    store = ChatStore(
        str(data_dir), my_wxid='wxid_owner',
        file_dir=str(file_dir), attach_dir=str(attach_dir),
    )
    return store, paths


def test_exact_file_hit_builds_available_card_without_leaking_path(tmp_path, monkeypatch):
    store, paths = make_exact_file_store(
        tmp_path,
        ['report.pdf'],
        [('report.pdf', b'%PDF-report'), ('unrelated.pdf', b'%PDF-unrelated')],
    )
    query = {'chat_ids': [CHATS[0]], 'kinds': ['file'],
             'text': {'terms': ['report'], 'fields': ['filename']}}

    def model(_settings, messages, tools, tool_choice):
        if not any(row.get('role') == 'tool' for row in messages):
            return {'role': 'assistant', 'tool_calls': [call(0, query)]}
        row = json.loads(messages[-1]['content'])['matches'][0]
        return {'role': 'assistant', 'content': f"文件 [{row['message_id']}]"}

    online(monkeypatch, model)
    monkeypatch.setattr(agent.attachments, 'extract_document_text', never)
    monkeypatch.setattr(agent.attachments, 'ocr_image', never)
    result = agent.answer_question(
        store, [{'username': CHATS[0], 'name': '项目群'}], CHATS, '找 report 文件', {})

    assert len(result['attachments']) == 1
    card = result['attachments'][0]
    citation = result['citations'][0]
    assert card['name'] == 'report.pdf'
    assert card['path'] == str(paths['report.pdf'])
    assert card['available'] is True
    assert card['evidence_id'] == citation['message_id']
    assert citation['file_path'] == card['path']
    assert citation['attachment_available'] is True
    assert [row['name'] for row in result['attachments']] == ['report.pdf']
    tool_payload = next(
        json.loads(row['content']) for row in result['_transcript'] if row['role'] == 'tool')
    assert 'attachment' not in tool_payload
    assert str(paths['report.pdf']) not in json.dumps(tool_payload, ensure_ascii=False)


def test_missing_exact_file_still_returns_unavailable_card(tmp_path, monkeypatch):
    store, _paths = make_exact_file_store(
        tmp_path, ['missing.pdf'], [('unrelated.pdf', b'%PDF-unrelated')])
    query = {'chat_ids': [CHATS[0]], 'kinds': ['file'],
             'text': {'terms': ['missing'], 'fields': ['filename']}}

    def model(_settings, messages, tools, tool_choice):
        if not any(row.get('role') == 'tool' for row in messages):
            return {'role': 'assistant', 'tool_calls': [call(0, query)]}
        row = json.loads(messages[-1]['content'])['matches'][0]
        return {'role': 'assistant', 'content': f"文件 [{row['message_id']}]"}

    online(monkeypatch, model)
    result = agent.answer_question(
        store, [{'username': CHATS[0], 'name': '项目群'}], CHATS, '找 missing 文件', {})

    assert len(result['attachments']) == 1
    card = result['attachments'][0]
    citation = result['citations'][0]
    assert card['name'] == 'missing.pdf'
    assert card['path'] == ''
    assert card['available'] is False
    assert card['evidence_id'] == citation['message_id']
    assert citation['file_path'] == ''
    assert citation['attachment_available'] is False
    assert [row['name'] for row in result['attachments']] == ['missing.pdf']


def test_repeated_exact_file_hits_are_deduped_and_keep_stable_message_id(tmp_path, monkeypatch):
    store, paths = make_exact_file_store(
        tmp_path, ['report.pdf'], [('report.pdf', b'%PDF-report')])
    query = {'chat_ids': [CHATS[0]], 'kinds': ['file'],
             'text': {'terms': ['report'], 'fields': ['filename']}}

    def model(_settings, messages, tools, tool_choice):
        tool_rows = [row for row in messages if row.get('role') == 'tool']
        if not tool_rows:
            return {'role': 'assistant', 'tool_calls': [call(0, query), call(1, query)]}
        rows = [json.loads(row['content'])['matches'][0] for row in tool_rows]
        assert rows[0]['message_id'] == rows[1]['message_id']
        return {'role': 'assistant', 'content': f"文件 [{rows[0]['message_id']}]"}

    online(monkeypatch, model)
    result = agent.answer_question(
        store, [{'username': CHATS[0], 'name': '项目群'}], CHATS, '找 report 文件', {})

    assert len(result['searches']) == 2
    assert len(result['citations']) == 1
    assert len(result['attachments']) == 1
    assert result['attachments'][0]['evidence_id'] == result['citations'][0]['message_id']
    assert result['attachments'][0]['path'] == str(paths['report.pdf'])


def test_exact_file_search_handles_wechat_xml_variants(tmp_path):
    ftype = (6 << 32) + 49
    write_shard(tmp_path / 'message' / 'message_0.db', {
        CHATS[0]: [
            (1, ftype, 1, 10, '<msg><appmsg><type>6</type><des>budget.pdf</des></appmsg></msg>', 0),
            (2, ftype, 1, 20, 'prefix<msg><appmsg><type>6</type><title>Budget & Tax.pdf</title></appmsg></msg>', 0),
            (3, ftype, 1, 30, '<msg><appmsg>', 0),
        ],
    })
    page = search_messages(ChatStore(str(tmp_path)), [CHATS[0]], {
        'kinds': ['file'],
        'text': {'terms': ['.pdf'], 'fields': ['filename']},
    })
    assert [row['filename'] for row in page['matches']] == [['Budget & Tax.pdf'], ['budget.pdf']]
    assert page['status'] == 'partial'
    assert page['failed_shards'] == ['message_0.db']


def test_nul_terminated_xml_and_sql_time_filter(tmp_path):
    ftype = (6 << 32) + 49
    write_shard(tmp_path / 'message' / 'message_0.db', {
        CHATS[0]: [
            (1, ftype, 1, 9, '<msg><appmsg>', 0),
            (2, ftype, 1, 10, '<msg><appmsg><type>6</type><title>budget.pdf</title></appmsg></msg>\x00\x00', 0),
            (3, 1, 1, 11, 'included', 0),
            (4, 1, 1, 12, 'excluded', 0),
        ],
    })
    store = ChatStore(str(tmp_path))
    page = search_messages(store, [CHATS[0]], {'time': {
        'from': '1970-01-01T00:00:10Z', 'to': '1970-01-01T00:00:12Z'},
        'sort': 'oldest'})
    assert page['status'] == 'complete'
    assert page['messages_loaded'] == {CHATS[0]: 2}
    assert [row['local_id'] for row in page['matches']] == [2, 3]
    assert page['matches'][0]['filename'] == ['budget.pdf']
    fractional = search_messages(store, [CHATS[0]], {'time': {
        'from': '1970-01-01T00:00:10.1Z', 'to': '1970-01-01T00:00:11.1Z'}})
    assert fractional['status'] == 'complete'
    assert fractional['messages_loaded'] == {CHATS[0]: 1}
    assert [row['local_id'] for row in fractional['matches']] == [3]
    assert search_messages(store, [CHATS[0]], {})['status'] == 'partial'


@pytest.mark.parametrize('final', [
    {'content': '<tool_calls:6124c78e><tool_call:6124c78e>search_wechat_messages'},
    {'content': '', 'tool_calls': [call(2, {})]},
])
def test_final_tool_retry_is_not_displayed_or_executed(store, monkeypatch, final):
    choices = []

    def model(_settings, messages, tools, tool_choice):
        choices.append(tool_choice)
        if len(choices) == 1:
            return {'role': 'assistant', 'tool_calls': [call(0, {'limit': 1})]}
        page = json.loads(messages[-1]['content'])
        assert page['next_cursor']
        if len(choices) == 2:
            return {'role': 'assistant', 'tool_calls': [
                call(1, {'limit': 1, 'cursor': page['next_cursor']})]}
        assert tool_choice == 'none'
        assert '如果证据不足，明确说目前不能确认' in messages[0]['content']
        return {'role': 'assistant', **final}

    online(monkeypatch, model)
    result = agent.answer_question(store, [], CHATS, '最后决定了什么？', {})
    assert len(choices) == 3
    assert len(result['searches']) == len(result['citations']) == 2
    assert '还有后续记录未查' in result['answer']
    assert '目前不能确认' in result['answer']
    assert result['_transcript'][-1] == {'role': 'assistant', 'content': result['answer']}


@pytest.mark.parametrize('requested_kinds', [['video', 'sticker'], ['image', 'video', 'sticker']])
def test_grouped_media_cards_follow_model_fallback_parameters(tmp_path, monkeypatch, requested_kinds):
    image_id, video_id, sticker_id = 'a' * 32, 'b' * 32, 'c' * 32
    images = tmp_path / 'images'
    stickers = tmp_path / 'stickers'
    images.mkdir()
    stickers.mkdir()
    image = images / f'{image_id}.png'
    video = tmp_path / 'video.mp4'
    sticker = stickers / f'{sticker_id}.gif'
    for path in (image, video, sticker):
        path.write_bytes(b'synthetic media')
    write_shard(tmp_path / 'message' / 'message_0.db', {CHATS[0]: [
        (1, 3, 1, 15, f'<msg><img md5="{image_id}"/></msg>', 0),
        (2, 3, 1, 35, '<msg><img/></msg>', 0),
        (3, 43, 1, 40, f'<msg><videomsg md5="{video_id}"/></msg>', 0),
        (4, 47, 1, 5, f'<msg><emoji md5="{sticker_id}"/></msg>', 0),
    ]})
    store = ChatStore(str(tmp_path), images_dir=str(images), sticker_dir=str(stickers))
    monkeypatch.setattr(store, '_find_video', lambda ident: str(video) if ident == video_id else '')
    query = {'kinds': ['image', 'video', 'sticker'], 'group_by': 'kind'}
    time = {'from': '1970-01-01T00:00:10Z', 'to': '1970-01-01T00:00:30Z'}

    def model(_settings, messages, tools, tool_choice):
        pages = [json.loads(m['content']) for m in messages if m['role'] == 'tool']
        if not pages:
            return {'role': 'assistant', 'tool_calls': [call(0, {**query, 'time': time})]}
        if len(pages) == 1:
            return {'role': 'assistant', 'tool_calls': [call(1, {**query, 'kinds': requested_kinds})]}
        assert list(pages[1]['groups']) == requested_kinds
        assert pages[1]['scope']['kinds'] == requested_kinds
        assert pages[1]['scope']['time'] == {}
        assert all('_media_ref' not in row and 'path' not in row
                   for page in pages for row in page['matches'])
        rows = pages[0]['matches'] + [row for row in pages[1]['matches'] if row['kind'] != 'image']
        return {'role': 'assistant', 'content': ' '.join(f"[{r['message_id']}]" for r in rows)}

    online(monkeypatch, model)
    question = '查这个月，没有的话就找最后一次'
    result = agent.answer_question(store, [], [CHATS[0]], question, {})
    assert len(result['citations']) == (4 if 'image' in requested_kinds else 3)
    assert [card['path'] for card in result['attachments']] == list(map(str, (image, video, sticker)))
    assert [card['kind'] for card in result['attachments']] == ['image', 'video', 'image']


@pytest.mark.parametrize('mode', ['available', 'missing', 'bad_key', 'thumbnail'])
def test_exact_image_card_decodes_only_cited_local_cache(tmp_path, monkeypatch, mode):
    from datetime import datetime
    from io import BytesIO
    from PIL import Image
    from app.core import discovery, media
    from Crypto.Cipher import AES
    from Crypto.Util import Padding
    import struct

    chat = CHATS[0]
    image_id, other_id = 'a' * 32, 'b' * 32
    timestamp = 1764504000
    attach = tmp_path / 'attach'
    images = tmp_path / 'images'
    folder = attach / hashlib.md5(chat.encode()).hexdigest() / datetime.fromtimestamp(timestamp).strftime('%Y-%m') / 'Img'
    folder.mkdir(parents=True)
    buffer = BytesIO()
    Image.new('RGB', (8, 6), 'red').save(buffer, format='PNG')
    png = buffer.getvalue()
    code, aes, xor = media.image_key_candidates('wxid_owner', ['123'])[0]
    aes_size = 16
    enc = AES.new(aes, AES.MODE_ECB).encrypt(Padding.pad(png[:aes_size], 16))
    encrypted = media.MAGIC_V2 + struct.pack('<LL', aes_size, 8) + b'\x00' + enc + png[16:-8] + bytes(v ^ xor for v in png[-8:])
    (folder / f'{other_id}_h.dat').write_bytes(encrypted)
    if mode != 'missing':
        (folder / f'{image_id}_h.dat').write_bytes(encrypted if mode != 'thumbnail' else b'bad')
        (folder / f'{image_id}_t.dat').write_bytes(encrypted)
    monkeypatch.setattr(discovery, 'find_kvcomm_codes', lambda: ['456'] if mode == 'bad_key' else [code])
    write_shard(tmp_path / 'message' / 'message_0.db', {chat: [
        (1, 3, 2, timestamp - 1, f'<msg><img md5="{other_id}"/></msg>', 0),
        (2, 3, 2, timestamp, f'<msg><img md5="{image_id}"/></msg>', 0),
    ]})
    store = ChatStore(str(tmp_path), images_dir=str(images), attach_dir=str(attach), my_wxid='wxid_owner')

    def model(_settings, messages, tools, tool_choice):
        if not any(m['role'] == 'tool' for m in messages):
            return {'role': 'assistant', 'tool_calls': [call(0, {'kinds': ['image'], 'limit': 2})]}
        rows = json.loads(messages[-1]['content'])['matches']
        assert not images.exists()  # search itself must not decrypt images
        return {'role': 'assistant', 'content': f"图片 [{rows[0]['message_id']}]"}

    online(monkeypatch, model)
    result = agent.answer_question(store, [], [chat], '最后一张图片', {})
    assert len(result['attachments']) == 1
    card = result['attachments'][0]
    expected = {'available': 'available', 'thumbnail': 'available', 'missing': 'not_found', 'bad_key': 'decode_failed'}[mode]
    assert card['media_status'] == expected
    assert card['available'] == (expected == 'available')
    assert not list(images.rglob(f'{other_id}*'))
    if card['available']:
        from pathlib import Path
        assert Path(card['path']).read_bytes() == png
        assert Path(card['path']).stem == image_id + ('_t' if mode == 'thumbnail' else '_h')
        # Repeating the same resolution must reuse the cached file.
        monkeypatch.setattr(media, 'decode_dat', never)
        refs = {}
        row = search_messages(store, [chat], {'kinds': ['image'], 'limit': 1}, media_refs=refs)['matches'][0]
        assert store.resolve_exact_media(row, refs[row['message_id']])['media'] == card['path']
    else:
        assert not list(images.rglob('*.png'))


@pytest.mark.parametrize('mode', ['available', 'missing', 'failed'])
def test_exact_voice_card_matches_timestamp_across_shards(tmp_path, monkeypatch, mode):
    from app.core import media
    chat = CHATS[0]
    write_shard(tmp_path / 'message' / 'message_0.db', {chat: [
        (1, 34, 2, 20, '<msg><voicemsg voicelength="4700"/></msg>', 0),
    ]})
    for i in range(2):
        with sqlite3.connect(tmp_path / 'message' / f'media_{i}.db') as c:
            c.execute('create table Name2Id(user_name text)')
            c.execute('insert into Name2Id values (?)', (chat,))
            c.execute('create table VoiceInfo(chat_name_id int, create_time int, local_id int, voice_data blob)')
            c.execute('insert into VoiceInfo values (1, 10, 1, ?)', (b'unrelated',))
            if i == 1 and mode != 'missing':
                c.execute('insert into VoiceInfo values (1, 20, 1, ?)', (b'exact',))
    voices = tmp_path / 'voices'
    store = ChatStore(tmp_path, voices_dir=str(voices), my_wxid='wxid_owner')
    converted = []

    def worker(batch):
        from pathlib import Path
        assert len(batch) == 1
        output, blob = batch[0]
        assert blob == b'exact'
        converted.append(blob)
        if mode == 'failed':
            return 0, 1
        Path(output).write_bytes(b'wave')
        return 1, 0

    monkeypatch.setattr(media, '_voice_batch_worker', worker)
    def model(_settings, messages, tools, tool_choice):
        if not any(m['role'] == 'tool' for m in messages):
            return {'role': 'assistant', 'tool_calls': [call(0, {'kinds': ['voice'], 'limit': 1})]}
        assert not converted
        row = json.loads(messages[-1]['content'])['matches'][0]
        return {'role': 'assistant', 'content': f"语音 [{row['message_id']}]"}
    online(monkeypatch, model)
    result = agent.answer_question(store, [], [chat], '最近的语音', {})
    card = result['attachments'][0]
    assert card['kind'] == 'voice'
    assert card['available'] == (mode == 'available')
    assert card['media_status'] == {'available': 'available', 'missing': 'not_found', 'failed': 'voice_decode_failed'}[mode]
    assert converted == ([] if mode == 'missing' else [b'exact'])
    assert len(list(voices.rglob('*.wav'))) == int(mode == 'available')
