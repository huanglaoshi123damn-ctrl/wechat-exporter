# -*- coding: utf-8 -*-
"""无本地模型时的离线聊天分析器。"""
from __future__ import annotations

import re
from typing import Any


TYPE_LABEL = {
    'image': '[图片]', 'file': '[文件]', 'link': '[链接]',
    'voice': '[语音]', 'video': '[视频]', 'transfer': '[转账/红包]',
    'chat_history': '[合并转发]', 'system': '[系统消息]',
}


def _kind(item: dict[str, Any]) -> str:
    return str(item['message'].get('kind') or item['message'].get('type') or 'text')


def _line(item: dict[str, Any], limit: int = 190) -> str:
    message = item['message']
    text = re.sub(r'\s+', ' ', item.get('text') or '').strip()
    if len(text) > limit:
        text = text[:limit] + '…'
    label = TYPE_LABEL.get(_kind(item), '')
    if label and not text.startswith(label):
        text = f'{label} {text}'.strip()
    return (
        f"[{item.get('evidence_id', '')}] {message.get('time') or '时间未知'} "
        f"{message.get('sender') or '未知'}：{text}"
    )


def _text_items(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [item for item in evidence if str(item.get('text') or '').strip() and _kind(item) != 'system']


def _bullets(items, limit=10):
    return [f'- {_line(item)}' for item in items[:limit]]


def _requirements(evidence):
    hits = [item for item in _text_items(evidence) if re.search(
        r'想做|想上|要做|需求|希望|诉求|目标|预算|周期|要求|最好能|一定要|要你们|全包|交付|出一份|报告',
        item['text'])]
    if not hits:
        return ['没有找到明显的需求/诉求描述。可以换一个客户群，或问得更具体。']
    return ['### 从聊天里梳理出的需求/诉求', *_bullets(hits, 10), '',
            '以上按原话摘录，未改写。连接本机模型后会进一步归纳成结构化清单。']


def _todos(evidence):
    hits = [item for item in _text_items(evidence) if re.search(
        r'待办|记得|别忘|提醒|安排|明天|下周|本周|周[一二三四五]|之前|截止|要发|要出|需要|负责|跟进|对一下|核对',
        item['text'])]
    return ['### 可能的待办/安排', *_bullets(hits, 12)] if hits else ['没有抽到明显的待办或安排。']


def _contacts(evidence):
    buckets = {'电话/手机': [], '邮箱': [], '链接': [], '快递单号': []}
    patterns = (
        ('电话/手机', r'(?:\+?86[- ]?)?1[3-9]\d[- ]?\d{4}[- ]?\d{4}|0\d{2,3}[- ]?\d{7,8}'),
        ('邮箱', r'[\w.+-]+@[\w-]+\.[\w.-]+'),
        ('链接', r'https?://[^\s，。、）)】]+'),
        ('快递单号', r'\b(?:SF|JD|YT|ZTO)\d{8,}\b'),
    )
    for item in _text_items(evidence):
        for label, pattern in patterns:
            for value in re.findall(pattern, item['text'], flags=re.IGNORECASE):
                if value not in buckets[label]:
                    buckets[label].append(value)
    found = [f'{label}：' + '、'.join(values) for label, values in buckets.items() if values]
    return found or ['没有抽到电话、邮箱、链接或快递单号。']
def _files(evidence):
    kinds = {'file', 'link', 'image', 'video', 'voice', 'chat_history'}
    hits = [item for item in evidence if _kind(item) in kinds]
    return ['### 文件 / 图片 / 链接 / 语音 / 视频', *_bullets(hits, 14)] if hits else [
        '所选聊天里没有找到文件、图片、链接或媒体记录。']


def _people(evidence):
    counts = {}
    for item in _text_items(evidence):
        sender = str(item['message'].get('sender') or '').strip()
        if sender and sender not in {'我', '系统'}:
            counts[sender] = counts.get(sender, 0) + 1
    ranked = sorted(counts.items(), key=lambda pair: pair[1], reverse=True)
    if not ranked:
        return ['所选记录里没有可识别的发送人。']
    lines = ['### 参与的人（按可见证据条数）']
    for name, count in ranked[:20]:
        hint = ' · 可能是关键人物' if re.search(r'总|经理|老师|博|主任|董事|客户|教授|医生|院长', name) else ''
        lines.append(f'- {name} — {count} 条{hint}')
    notable = [name for name, _ in ranked if re.search(r'总|经理|老师|博|主任|董事|客户|教授|医生|院长', name)]
    if notable:
        lines += ['', '值得重点关注的称呼：' + '、'.join(notable) + '。']
    return lines


def _expertise(evidence):
    skills = ['测序', '单细胞', '空间转录组', '甲基化', '生信', '分析报告', '综述',
              '建库', '聚类', '注释', '拟时序', '细胞通讯', '报价', '项目管理',
              'AI', '自动化', '模型', '早筛']
    found, hits = {}, []
    for item in _text_items(evidence):
        matched = [skill for skill in skills if skill.lower() in item['text'].lower()]
        if matched:
            hits.append(item)
            for skill in matched:
                found[skill] = found.get(skill, 0) + 1
    if not found:
        return ['所选记录里没有明显的技能或经验信号；可以换一段聊天更多的记录。']
    tags = sorted(found, key=lambda skill: found[skill], reverse=True)
    return ['### 从聊天里能看出的经验/特长', '关键词：' + '、'.join(tags), '', *_bullets(hits, 8)]


def _overview(evidence):
    senders, kinds, times = {}, {}, []
    for item in evidence:
        message = item['message']
        sender = str(message.get('sender') or '').strip()
        kind = _kind(item)
        if sender:
            senders[sender] = senders.get(sender, 0) + 1
        kinds[kind] = kinds.get(kind, 0) + 1
        if message.get('time'):
            times.append(str(message['time']))
    times.sort()
    lines = ['### 整体情况', f'- 消息：当前载入 {len(evidence)} 条' +
             (f'，时间范围 {times[0]} → {times[-1]}' if times else '')]
    lines.append('- 类型：' + '，'.join(
        f'{TYPE_LABEL.get(kind, kind)} {count}' for kind, count in kinds.items()))
    top = sorted(senders.items(), key=lambda pair: pair[1], reverse=True)[:8]
    if top:
        lines.append('- 主要发言者：' + '、'.join(f'{name}（{count}）' for name, count in top))
    key = [item for item in _text_items(evidence) if re.search(
        r'背景|需求|希望|诉求|目标|预算|周期|决定|就按|没问题|合作|报价|待办|安排', item['text'])]
    if key:
        lines += ['', '### 几条关键线索', *_bullets(key, 10)]
    return lines


def _search(evidence, question):
    tokens = set(re.findall(r'[a-z0-9_]{2,}', question.lower()))
    for run in re.findall(r'[\u4e00-\u9fff]{2,}', question):
        tokens.update(run[i:i + 2] for i in range(len(run) - 1))
    hits = [item for item in _text_items(evidence) if any(
        token.lower() in item['text'].lower() for token in tokens)]
    if hits:
        return [f'### 搜到 {len(hits)} 条相关记录', *_bullets(hits, 12)]
    if tokens:
        return [f"没有搜到包含「{'、'.join(sorted(tokens))}」的明确记录。"]
    return ['问题中没有足够的检索词，换一种更具体的问法会更准确。']


def answer(question: str, evidence: list[dict[str, Any]], model_note: str) -> str:
    """按问题意图选择离线分析器，返回稳定的 Markdown 风格文本。"""
    if not evidence:
        return ('没有在所选聊天中找到可用于回答的文字内容。这不代表聊天里没有相关信息；'
                '也可能相关内容只存在于尚未准备的图片、语音或文件中。')
    lower = (question or '').lower()
    if re.search(r'需求|想做|想上|要做|诉求|要我们|想要什么|客户要|客户想|关注什么', question):
        body = _requirements(evidence)
    elif re.search(r'待办|任务|安排|要做的事|todo|跟进|提醒|截止|deadline', lower):
        body = _todos(evidence)
    elif re.search(r'联系方式|电话|手机|邮箱|微信号|怎么联系|号码|链接|网址|单号', question):
        body = _contacts(evidence)
    elif re.search(r'文件|附件|资料|图片|照片|发过什么|清单', question):
        body = _files(evidence)
    elif re.search(r'关键人物|人物|有谁|参与|人脉|重点维护|谁在|认识谁', question):
        body = _people(evidence)
    elif re.search(r'经验|特长|优势|擅长|能力|画像|做过什么|技能', question):
        body = _expertise(evidence)
    elif re.search(r'梳理|总结|概况|整体|大概|讲了什么|聊了什么|摘要|总览|情况', question):
        body = _overview(evidence)
    else:
        body = _search(evidence, question)
    return '\n'.join([f'{model_note}。以下是基于所选聊天原话整理的本地分析：', '', *body, '',
                      '这是本地摘录分析，不会把聊天内容发到外网；连接本机模型后可得到更完整的归纳答案。'])
