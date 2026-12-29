from finetune import run
from rag import UNKNOWN, answer, build_retriever


def test_retrouve_la_bonne_procedure():
    result = answer(build_retriever(), "Que faire si une palette est endommagée ?")
    assert result["sources"][0] == "Réception et qualité"


def test_refuse_hors_sujet():
    assert answer(build_retriever(), "Quelle météo demain à Marseille ?")["answer"] == UNKNOWN


def test_fine_tuning_meilleur_que_le_hasard():
    assert run()["fine_tuned"] > 0.5
