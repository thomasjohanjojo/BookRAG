# BookRAG
A minimalist RAG pipeline for querying PDF books. It will also:
    - Write the results of a query into a docx file


# Project-Structure
```text
BookRAG/
├── Abstract_Contract_Test_Classes/
│   └── test_document_writer_contract.py
├── AI_Tools/
│   └── DocxDocumentWriter.py
├── Interfaces/
│   ├── ChunkerAbstractBaseClass.py
│   ├── DocumentWriterToolAbstractBaseClass.py
│   ├── EmbedderAbstractBaseClass.py
│   ├── GeneratorAbstractBaseClass.py
│   └── VectorStoreAndRetrieveAbstractBaseClass.py
├── chroma_db/
├── data/
├── chunker.py
├── embedder.py
├── generator.py
├── main.py
├── VectorStoreAndRetrieve.py
├── test_chunker.py
├── test_docx_document_writer.py
├── test_embedder.py
├── test_generator.py
├── test_vectorStoreAndRetrieve.py
├── requirements.txt
├── run_rag.bat
├── LICENSE
└── README.md
```



# Design principles followed:
The modules all are implementations of interfaces, as per the dependency injection design pattern.

# Testing principles followed:
Similar to dependency injection, we define abstract test classes from which the concrete test classes will be derived so that we have uniformity between the tests of different concrete implementations of the same abstract classes. For now only the Document writer tests are in such a pattern, the older tests are still just direct concrete test classes without an abstract generalized test class.


# Chunker
The chunking strategy followed is Recursive splitting

# Ollama 
Since we are using Ollama to set up the local llm, make sure to download and install ollama, and the llm being used by the generator


# HOW TO RUN:
To run the application, run the batch file: run_rag.bat. Make sure that ollama is properly installed and set up
