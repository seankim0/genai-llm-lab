"""Transparent retrieval metrics and conservative extractive grounding checks."""
import json
from pathlib import Path
from src.rag import Retriever, answer


def retrieval_metrics(retrieved_ids, relevant_ids):
    predicted, truth = set(retrieved_ids), set(relevant_ids)
    tp = len(predicted & truth)
    precision = tp / len(predicted) if predicted else (1.0 if not truth else 0.0)
    recall = tp / len(truth) if truth else (1.0 if not predicted else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'precision_at_k': precision, 'recall_at_k': recall, 'f1_at_k': f1,
            'hit_at_k': int(bool(predicted & truth)) if truth else int(not predicted)}


def evaluate(doc_dir='data/docs', dataset='data/eval.jsonl', output='results/evaluation.json', top_k=2, threshold=0.12):
    retriever = Retriever(doc_dir)
    cases = [json.loads(line) for line in Path(dataset).read_text(encoding='utf-8').splitlines() if line.strip()]
    if not cases:
        raise ValueError('Evaluation dataset is empty')
    rows = []
    for case in cases:
        result = answer(retriever, case['question'], top_k, threshold)
        # Only documents above the evidence threshold count as retrieved for evaluation.
        eligible = [item['doc_id'] for item in result['retrieved'] if item['score'] >= threshold]
        metrics = retrieval_metrics(eligible, case['relevant_docs'])
        cited = result['citations']
        citation_valid = all(name in retriever.docs for name in cited)
        # This check is exact extractive support, NOT LLM faithfulness or factual correctness.
        extractive_support = bool(cited) and citation_valid and all(result['answer'] == retriever.docs[name] for name in cited)
        correct_abstention = result['abstained'] == (len(case['relevant_docs']) == 0)
        rows.append({'question': case['question'], 'reference_answer': case.get('reference_answer'),
                     'relevant_docs': case['relevant_docs'], 'retrieved_docs': eligible,
                     'answer': result['answer'], 'citations': cited, 'abstained': result['abstained'],
                     'citation_valid': citation_valid, 'extractive_support': extractive_support,
                     'correct_abstention': correct_abstention, **metrics})
    summary = {key: sum(row[key] for row in rows) / len(rows) for key in
               ['precision_at_k', 'recall_at_k', 'f1_at_k', 'hit_at_k', 'correct_abstention']}
    summary['supported_answer_rate'] = sum(row['extractive_support'] for row in rows if not row['abstained']) / max(1, sum(not row['abstained'] for row in rows))
    summary['cases'] = len(rows)
    report = {'settings': {'top_k': top_k, 'threshold': threshold, 'answer_mode': 'extractive_baseline'},
              'summary': summary, 'cases': rows}
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report
