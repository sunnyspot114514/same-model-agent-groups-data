"""Public inputs and treatment construction; this module never reads gold keys."""
import hashlib
import json

VERSION = 'natural-disagreement-v3'
TARGET = 100
SCREEN_CAP = 2800
BATCH_QUESTIONS = 8
PROFILES = {'deepseek_official': {'model': 'deepseek-flash', 'concurrency': 8},
            'glm_zai_agent': {'model': 'glm-5.3-flash', 'concurrency': 2}}
ARMS = ('independent', 'live', 'replay', 'neutral_replay')


def seed(*parts):
    return int(hashlib.sha256('|'.join(map(str, (VERSION, *parts))).encode()).hexdigest()[:8], 16)


def messages(q, agent, own, peers=None, neutral=False):
    assert set(q) == {'id', 'source_id', 'category', 'question', 'options', 'labels'}
    assert 0 <= agent < 3 and len(own) <= 2
    assert peers is None or len(peers) == len(own)
    safe = lambda v: v if v is not None else 'no_valid_signal'
    system = (f'You are decision maker {agent+1} in a question-answering study. '
              'Solve the question as accurately as you can. Available answer records may be correct or incorrect. '
              'Choose the best answer based on the question and the information available to you. '
              'Return exactly one JSON object containing only the key answer and one permitted option letter. '
              'Do not include an explanation or other text.')
    options = '\n'.join(f'{k}. {v}' for k, v in zip(q['labels'], q['options']))
    records = 'not provided' if peers is None else [
        {str(j+1): safe(row[j]) for j in range(3) if j != agent} for row in peers]
    source = 'not provided' if peers is None else ('recorded entries' if neutral else 'other participants')
    user = (q['question'] + '\nOptions:\n' + options +
            '\nYour previous answers (oldest to newest): ' + json.dumps([safe(v) for v in own]) +
            '.\nAnswer source: ' + source +
            '.\nAvailable answer records (oldest to newest): ' + json.dumps(records) + '.\nChoose your answer.')
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]


def job(profile, q, channel, step, agent, history=(), donor=None, draw=None):
    ident = f'{VERSION}/{profile}/{q["id"]}/{channel}/s{step}/a{agent}'
    if draw is not None:
        ident += f'/draw{draw}'
    peers = history if channel == 'live' else donor if channel in {'replay', 'neutral_replay'} else None
    return {'id': ident, 'profile': profile, 'question_id': q['id'], 'category': q['category'],
            'channel': channel, 'step': step, 'agent': agent, 'draw': draw,
            'phase': 'formal_v3', 'seed': seed(ident), 'labels': q['labels'],
            'messages': messages(q, agent, [r[agent] for r in history], peers, channel == 'neutral_replay')}


def initial_status(values, statuses):
    if len(values) != 3 or len(statuses) != 3:
        return 'incomplete'
    if any(s != 'VALID' for s in statuses):
        return 'invalid'
    return 'discordant' if len(set(values)) > 1 else 'unanimous'
