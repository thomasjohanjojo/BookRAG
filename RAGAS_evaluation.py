from ragas import evaluate, SingleTurnSample, EvaluationDataset
from main import BookRAGGraph
import json

from langchain_ollama import ChatOllama
from ragas.llms import LangchainLLMWrapper, BaseRagasLLM

from langchain_community.embeddings import HuggingFaceEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper

from ragas.metrics import Faithfulness, ResponseRelevancy, LLMContextPrecisionWithReference, LLMContextRecall

from ragas import RunConfig

import pandas as pd

# Import your concrete implementations
from chunker import RecursiveSplittingPageChunker
from embedder import MiniLMEmbedder
from VectorStoreAndRetrieve import ChromaDBVectorStoreAndRetrieve
from generator import OllamaGenerator
from AI_Tools.DocxDocumentWriter import DocxDocumentWriter



# FUNCTIONS:
def display_evaluation_results(
    result,
    test_suite_path: str = "RAGAS_RAG_test_suite.json",
    output_csv_path: str = r"D:\UnityProjecktTwo\BookRAG\EvaluationReport\ragas_evaluation_report.csv",
    top_n_worst: int = 5,
) -> pd.DataFrame:
    """
    Formats, prints, and exports a RAGAS EvaluationResult object.

    Args:
        result: The EvaluationResult object returned by ragas.evaluate().
        test_suite_path (str): Path to the JSON file containing test metadata.
        output_csv_path (str): Destination path for the exported CSV report.
        top_n_worst (int): Number of lowest-scoring questions to print for debugging.

    Returns:
        pd.DataFrame: The full evaluation table with attached metadata.
    """
    # Prevent Pandas from hiding columns with '...' in the terminal
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)

    # 1. Print dataset-wide average scores
    print("\n" + "=" * 50)
    print("1. OVERALL RAGAS AVERAGES")
    print("=" * 50)
    print(result)

    # 2. Convert to DataFrame and align metadata from golden_test_suite.json
    results_df = result.to_pandas()
    with open(test_suite_path, "r", encoding="utf-8") as f:
        test_suite = json.load(f)[: len(results_df)]

    results_df["id"] = [item.get("id") for item in test_suite]
    results_df["category"] = [item.get("category") for item in test_suite]
    results_df["source_pages"] = [item.get("source_pages") for item in test_suite]

    metric_cols = [
        col
        for col in ["faithfulness", "answer_relevancy", "llm_context_precision_with_reference", "context_recall"]
        if col in results_df.columns
    ]

    # 3. Print averages grouped by query category
    print("\n" + "=" * 50)
    print("2. AVERAGES BY QUERY CATEGORY")
    print("=" * 50)
    print(results_df.groupby("category")[metric_cols].mean().round(3))

    # 4. Print the lowest-scoring questions to inspect exact failures
    results_df["mean_score"] = results_df[metric_cols].mean(axis=1)
    worst_rows = results_df.sort_values(by="mean_score", ascending=True).head(top_n_worst)

    print("\n" + "=" * 50)
    print(f"3. LOWEST-SCORING QUESTIONS (TOP {len(worst_rows)} TO DEBUG)")
    print("=" * 50)
    for _, row in worst_rows.iterrows():
        print(f"[ID {row['id']} | {row['category']} | Pages {row['source_pages']}]")
        print(f"Q: {row['user_input']}")
        print(
            f"Scores -> Faithfulness: {row['faithfulness']:.2f} | "
            f"Relevancy: {row['answer_relevancy']:.2f} | "
            f"Precision: {row['llm_context_precision_with_reference']:.2f} | "
            f"Recall: {row['context_recall']:.2f}"
        )
        print(f"Expected : {row['reference']}")
        print(f"Generated: {row['response']}")
        print("-" * 50)

    # 5. Export the full report to CSV
    results_df.to_csv(output_csv_path, index=False)
    print(f"\nFull report saved to {output_csv_path}")

    return results_df


def produce_evaluation_dataset_by_looping_the_testsuite_in_RAG(test_suite_json, bookRAGGraphObject):
    completed_set_of_single_turn_samples = []

    for test_item in test_suite_json:
        initial_state = {
        "action": "retrieve",
        "pdf_path": "",
        "querry": test_item["question"],
        "retrieved_chunks_and_metadata_tuple":([],[]),
        "response_from_llm":"",
        "messages":[],
        }

        final_state = bookRAGGraphObject.graph.invoke(initial_state)

        finalized_test_sample = SingleTurnSample(
        user_input=final_state["querry"],
        retrieved_contexts=final_state["retrieved_chunks_and_metadata_tuple"][0],
        response=final_state["response_from_llm"],
        reference=test_item.get("ground_truth"),
        )

        completed_set_of_single_turn_samples.append(finalized_test_sample)


    evaluation_dataset = EvaluationDataset(samples=completed_set_of_single_turn_samples)
    return evaluation_dataset



# MAIN CODE:
file_path_of_test_suite = r"D:\UnityProjecktTwo\BookRAG\RAGAS_RAG_test_suite.json"
with open (file_path_of_test_suite, "r", encoding="utf-8") as file:
    test_suite_json = json.load(file)



# Dependency Injection: Instantiate your concrete classes
print("Initializing RAG components...")
chunker = RecursiveSplittingPageChunker(chunk_size=500, chunk_overlap=100)
embedder = MiniLMEmbedder()
vector_store = ChromaDBVectorStoreAndRetrieve()
generator = OllamaGenerator() 
document_writer = DocxDocumentWriter()
    
# Setting up the graph
bookRAGGraphObject = BookRAGGraph(chunker= chunker,
                                  embedder= embedder,
                                  vector_store_and_retrieve=vector_store,
                                  generator=generator,
                                  document_writer=document_writer)





evaluation_dataset = produce_evaluation_dataset_by_looping_the_testsuite_in_RAG(test_suite_json, bookRAGGraphObject)

full_path_of_location_to_store_evaluation_dataset = r"D:\UnityProjecktTwo\BookRAG\EvaluationDataset\captured_evaluation_dataset.jsonl"
evaluation_dataset.to_jsonl(full_path_of_location_to_store_evaluation_dataset)

ollama_chat_client = ChatOllama(
    model="qwen2.5:3b",
    temperature=0,
)

evaluator_llm_Ragas_Wrapper = LangchainLLMWrapper(ollama_chat_client)

# Verify its type (prints: True)
print(isinstance(evaluator_llm_Ragas_Wrapper, BaseRagasLLM))


huggingface_embeddings_client = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
)

evaluator_embeddings_wrapper = LangchainEmbeddingsWrapper(huggingface_embeddings_client)

metrics = [
    Faithfulness(),
    ResponseRelevancy(),
    LLMContextPrecisionWithReference(),
    LLMContextRecall(),
]


run_config = RunConfig(max_workers=1, timeout=180)

evaluationResult = evaluate(dataset=evaluation_dataset,
                            metrics=metrics,
                            llm=evaluator_llm_Ragas_Wrapper,
                            embeddings=evaluator_embeddings_wrapper,
                            run_config=run_config)


results_df = display_evaluation_results(evaluationResult, test_suite_path=file_path_of_test_suite)