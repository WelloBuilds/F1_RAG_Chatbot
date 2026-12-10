
from nlu import analyze
from retrieval import retrieve


def process_question(question):
    # 1. NLU
    nlu_result = analyze(question)

    if nlu_result["status"] != "ok":
        return nlu_result

    # 2. Get the intent and extracted parameters
    intent = nlu_result["intent"]
    entities = nlu_result["slots"]

    # 3. Execute the matching Cypher template
    retrieval_result = retrieve(intent, entities)

    # 4. Return the actual results
    return {
        "question": question,
        "intent": intent,
        "parameters": retrieval_result["parameters"],
        "results": retrieval_result["results"],
        "status": retrieval_result["status"],
        "message": retrieval_result["message"],
    }


if __name__ == "__main__":
    from pprint import pprint

    questions = [
        "What was Lewis Hamilton's result at the British Grand Prix in 2021?",
        "What were Mercedes' standings in the 2021 season?",
    ]

    for question in questions:
        print(f"\nQUESTION: {question}")
        pprint(process_question(question))