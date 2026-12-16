from src.rag import Retriever, answer
from src.evaluation import retrieval_metrics, evaluate


def test_retrieval():
    retriever = Retriever('data/docs')
    assert retriever.search('What is model validation?', 1)[0]['doc_id'] == 'model_validation.txt'


def test_abstention():
    result = answer(Retriever('data/docs'), 'quantum banana xyz', 2)
    assert result['abstained']
    assert not result['citations']


def test_metrics():
    result = retrieval_metrics(['a', 'b'], ['a'])
    assert result['precision_at_k'] == 0.5
    assert result['recall_at_k'] == 1.0


def test_evaluation(tmp_path):
    result = evaluate(output=str(tmp_path / 'report.json'))
    assert result['summary']['cases'] == 4
    assert (tmp_path / 'report.json').exists()
