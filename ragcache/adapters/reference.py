"""Optional immutable baseline replay; missing/incompatible records use real RAG.

This adapter contains no experiment-specific paths, selection or scoring code.
The caller supplies an exact compatibility identity (corpus/model/prompts/judge).
"""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math

from ..types import RAGAnswer


class ReferenceBackend:
    def __init__(self, records, *, identity, fallback, documents, availability_error=None):
        if not isinstance(identity, dict) or not identity:
            raise ValueError('Baseline compatibility identity must be explicit')
        self.availability_error = availability_error
        if not isinstance(records, dict):
            self.availability_error = 'incompatible baseline file: expected a question-keyed object'
            records = {}
        self.records = deepcopy(records)
        self.identity = deepcopy(identity)
        self.fallback = fallback
        self.documents = documents

    def compatible(self, question, record):
        if not isinstance(record, dict):
            return 'record is not an object'
        if record.get('question') != question or record.get('identity') != self.identity:
            return 'question or compatibility identity mismatch'
        if not isinstance(record.get('answer'), str) or not record['answer'].strip():
            return 'missing baseline answer'
        evidence = record.get('evidence')
        if (not isinstance(evidence, list) or not evidence or any(not isinstance(i, str) for i in evidence)
                or len(evidence) != len(set(evidence)) or any(not self.documents.contains(i) for i in evidence)):
            return 'missing or incompatible evidence'
        if type(record.get('score')) not in (int, float) or not math.isfinite(record['score']) or not 0 <= record['score'] <= 4:
            return 'missing or invalid baseline score'
        for key in ('total_tokens', 'input_tokens', 'output_tokens', 'iterations', 'active_seconds'):
            if key not in record:
                return 'missing baseline cost/time field: ' + key
            v = record[key]
            if v is not None and (type(v) not in (int, float) or not math.isfinite(v) or v < 0):
                return 'invalid baseline cost/time field: ' + key
        return None

    def answer(self, question, *, trace):
        record = self.records.get(question)
        identity = hashlib.sha256(json.dumps({'question': question, 'identity': self.identity, 'record': record,
                                             'availability_error': self.availability_error},
                                            sort_keys=True).encode()).hexdigest()
        previous = trace.load('reference_result')
        if previous:
            if previous['identity'] != identity:
                raise ValueError('Baseline configuration changed since checkpoint')
            saved = previous['result']
            return RAGAnswer(saved['answer'], tuple(saved['evidence']), saved['metadata'])
        reason = self.availability_error or ('baseline record missing' if record is None else self.compatible(question, record))
        if reason is None:
            result = RAGAnswer(record['answer'], tuple(record['evidence']), {
                'total_tokens': record['total_tokens'], 'active_seconds': record['active_seconds'],
                'iterations': record['iterations'], 'score': record['score'],
                'external_usage': {k: record[k] for k in ('input_tokens', 'output_tokens', 'total_tokens')},
                'baseline': {'status': 'replayed', 'record_sha256': identity, 'actual_rag_requests': 0,
                             'answer_score_cost_time_reused': True}})
            trace.emit('baseline_replayed', record_sha256=identity, actual_rag_requests=0)
        else:
            status = 'incompatible' if self.availability_error and 'incompatible' in self.availability_error else ('missing' if record is None else 'incompatible')
            trace.emit('baseline_fallback', status=status, reason=reason)
            if self.fallback is None:
                raise RuntimeError('Real fallback backend is required for ' + status + ' baseline')
            fresh = self.fallback.answer(question, trace=trace)
            result = RAGAnswer(fresh.answer, fresh.evidence, {**fresh.metadata,
                'baseline': {'status': status, 'reason': reason, 'execution': 'real',
                             'answer_score_cost_time_reused': False}})
        trace.save('reference_result', {'identity': identity, 'result': asdict(result)})
        return result
