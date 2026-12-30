# -*- coding: utf-8 -*-
"""本地智能体按需解析微信原始媒体，不能把缓存未命中误报成已清理。"""
import os

from app.core import agent, decrypt
from app.core.export import (ChatStore, MISSING_IMAGE, MISSING_VIDEO,
                             MISSING_VOICE)


def _bare_store():
    store = object.__new__(ChatStore)
    store.attach_dir = 'attach'
    store.images_dir = 'images'
    store.voices_dir = 'voices'
    store.media_dbs = ['media_0.db']
    store.my_wxid = 'wxid_self'
    store.ffmpeg = 'ffmpeg'
    store._image_codes = []
    store._image_index = None
    store._image_suffix = None
    store.video_roots = []
    store.video_cache = ''
    store._video_index = {}
    store._video_name_index = None
    return store


def test_hydrate_message_media_updates_all_local_media(tmp_path, monkeypatch):
    image = tmp_path / 'image.png'
    voice = tmp_path / 'voice.wav'
    video = tmp_path / 'video.mp4'
    for path in (image, voice, video):
        path.write_bytes(b'x')

    store = _bare_store()
    monkeypatch.setattr(
        'app.core.export.decode_exact_image',
        lambda *args, **kwargs: (str(image), 'available'))
    monkeypatch.setattr(
        'app.core.export.decode_exact_voice',
        lambda *args, **kwargs: (str(voice), 'available'))
    store._find_video_original = lambda md5: str(video)
    store._find_video = lambda md5: str(video)

    image_msg = {'kind': 'image', 'text': '[图片]' + MISSING_IMAGE,
                 'media': '', 'image_md5': 'a' * 32, 'ts': 1, 'local_id': 11}
    voice_msg = {'kind': 'voice', 'text': '[语音 3s]' + MISSING_VOICE,
                 'media': '', 'ts': 2, 'local_id': 12}
    video_msg = {'kind': 'video', 'text': '[视频]' + MISSING_VIDEO,
                 'media': '', 'original_media': '', 'video_md5': 'b' * 32,
                 'ts': 3, 'local_id': 13}

    store.hydrate_message_media('chat', image_msg)
    store.hydrate_message_media('chat', voice_msg)
    store.hydrate_message_media('chat', video_msg)

    assert image_msg['media'] == str(image)
    assert voice_msg['media'] == str(voice)
    assert video_msg['original_media'] == str(video)
    assert video_msg['media'] == str(video)
    assert MISSING_IMAGE not in image_msg['text']
    assert MISSING_VOICE not in voice_msg['text']
    assert MISSING_VIDEO not in video_msg['text']


def test_build_evidence_uses_store_hydrator(tmp_path):
    media = tmp_path / 'resolved.jpg'
    media.write_bytes(b'image')

    class Store:
        def __init__(self):
            self.message = {
                'local_id': 1, 'ts': 100, 'time': '2026-01-01 10:00:00',
                'sender': '我', 'kind': 'image',
                'text': '[图片]' + MISSING_IMAGE, 'media': '',
                'content': {'kind': 'image', 'text': '[图片]'},
            }
            self.hydrated = 0

        def messages(self, username, limit=None):
            return [self.message]

        def hydrate_message_media(self, username, message):
            self.hydrated += 1
            message['media'] = str(media)
            message['text'] = '[图片]'
            return message

    store = Store()
    bundle = agent.build_evidence(
        store, [{'username': 'c1', 'name': '测试'}], ['c1'],
        '最近一张图片', agent.AgentSettings(max_context_chars=120000),
    )
    assert store.hydrated == 1
    assert bundle['attachments']
    assert bundle['attachments'][0]['kind'] == 'image'
    assert bundle['attachments'][0]['available'] is True


def test_multi_kind_request_returns_one_attachment_per_kind():
    rows = [
        {'kind': kind, 'name': kind, 'path': f'C:/x/{kind}', 'url': '',
         'available': True, 'ts': index, 'local_id': index}
        for index, kind in enumerate(('file', 'video', 'image', 'voice'), 1)
    ]
    ranked = agent._rank_attachments(
        rows, '列出最近的图片、视频、语音和文件消息各 1 条',
        planned_kinds={'file', 'video', 'image', 'voice'}, latest_only=True,
    )
    assert {row['kind'] for row in ranked} == {'file', 'video', 'image', 'voice'}


def test_chat_db_rels_excludes_fts_and_indexes_and_adds_hardlink(tmp_path):
    (tmp_path / 'message').mkdir()
    (tmp_path / 'hardlink').mkdir()
    for name in ('message_0.db', 'media_0.db', 'message_fts.db',
                 'message_resource.db'):
        (tmp_path / 'message' / name).write_bytes(b'')
    (tmp_path / 'hardlink' / 'hardlink.db').write_bytes(b'')

    rels = decrypt.chat_db_rels(str(tmp_path))
    assert 'hardlink/hardlink.db' in rels
    assert 'message/message_0.db' in rels
    assert 'message/media_0.db' in rels
    assert 'message/message_fts.db' not in rels
    assert 'message/message_resource.db' not in rels

    store = ChatStore(str(tmp_path))
    assert [os.path.basename(path) for path in store.message_dbs] == ['message_0.db']
    assert [os.path.basename(path) for path in store.media_dbs] == ['media_0.db']
def test_exact_voice_falls_back_when_shard_name_id_is_stale(tmp_path, monkeypatch):
    import sqlite3
    from app.core import media

    db = tmp_path / 'media_1.db'
    con = sqlite3.connect(db)
    con.execute('create table Name2Id (user_name text)')
    con.execute('create table VoiceInfo (chat_name_id int, create_time int, '
                'local_id int, voice_data blob)')
    con.execute('insert into Name2Id(rowid, user_name) values (1, ?)', ('chat',))
    con.execute('insert into VoiceInfo values (2, 100, 7, ?)', (b'voice',))
    con.commit()
    con.close()

    def fake_worker(tasks):
        output, _blob = tasks[0]
        with open(output, 'wb') as handle:
            handle.write(b'WAVE')
        return 1, 0

    monkeypatch.setattr(media, '_voice_batch_worker', fake_worker)
    path, status = media.decode_exact_voice(
        [str(db)], str(tmp_path / 'voices'), 'chat', 7, 100)
    assert status == 'available'
    assert os.path.isfile(path)