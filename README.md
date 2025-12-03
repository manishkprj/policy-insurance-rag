# Insurance Policy RAG System - README

---

## 1. Problem Statement

Modern insurance companies deal with large volumes of policy documents.
Agents and customers often struggle to quickly find accurate information (eligibility, claims, loans, etc.).

**Challenges:**
- Manual reading is time-consuming.
- Traditional keyword search is inaccurate.
- Customers expect instant, accurate responses.

**This project solves:**
Building a Retrieval-Augmented Generation (RAG) system specialized for Insurance Policy Documents.

---

## 2. Project Goal

**Objectives:**
- Enable semantic document search.
- Allow users to upload multiple policy PDFs.
- Support real-time question answering from those documents.
- Provide source reference (document/page info).
- Allow live configuration updates without restarting.

**Expected Outcomes:**
- Faster information retrieval.
- Transparent and trusted AI responses.
- Highly customizable and interactive experience.

---

## 3. Data Sources

- **Input:** PDF policy documents (e.g., HDFC Life Policies).
- **Processing:** Uploaded via UI → Parsed into nodes → Embedded into a vector database (ChromaDB).
- **Format Flow:**
  - PDF files → Text chunks (nodes) → Vector embeddings.

---

## 4. Design Choices

| Component             | Choice                                | Reasoning                                  |
|-----------------------|--------------------------------------|-------------------------------------------|
| LLM                   | OpenAI GPT-4o-mini                   | Highly accurate, affordable, fast.        |
| Embedding Models      | OpenAIEmbedding, HuggingFace         | Flexibility between paid and open models. |
| Text Splitters        | SentenceSplitter, SemanticSplitter   | Chunking strategies depending on content. |
| Vector DB             | ChromaDB                             | Lightweight, simple vector storage.       |
| Backend Framework     | Flask                                | Fast prototyping and API exposure.        |
| Frontend UI           | HTML, Bootstrap, Vanilla JS          | Fast, responsive, beautiful UI.           |
| Caching               | DiskCache                            | For fast repeated query responses.        |

---

## 5. System Architecture

### Components:
- Upload module
- Node parser
- Index store (ChromaDB)
- Query engine builder
- Dynamic configuration manager
- Reranker module
- Router Query Engine
- Cache manager
- Document persistence and retrieval manager
- Evaluation pipeline
- UI chat system

### Retrieval Augmented Generation (RAG)
Stages within RAG include:
- Retrieving Information using LlamaIndex
- Semantic Searching
- Reranking
- Answer Generation

---

## 6. System Layers

Described module-wise inside the project for clean separation:

1. **Document Loader Module** - Load PDFs into memory.
2. **Node Parser Module** - Split documents into nodes.
3. **Chroma Service Module** - Manage ChromaDB operations.
4. **Storage Service Module** - File system operations.
5. **Vector Store Module** - Build VectorStoreIndex.
6. **Query Engine Builder Module** - Build retrieval pipelines.
7. **Router Query Engine Builder Module** - Build smart RouterQueryEngine.
8. **Tool Builder Module** - Build standardized tools for Router.
9. **Response Evaluator Module** - Evaluate LLM responses.
10. **Cache Manager Service** - DiskCache management.
11. **RAG Service Module** - Central query orchestrator.
12. **Configuration Settings Module** - Dynamic settings manager.
13. **Chroma Document Persistence Manager** - Save/load documents.
14. **Wrapped Query Engine Module** - Standardize callable engines.

---

## 7. Backend Challenges Faced During Development

- Saving full documents into ChromaDB.
- Handling RouterQueryEngine compatibility.
- Managing metadata standards.
- Dynamic chunking strategies.
- Reranking pipeline consistency.
- Cache validity management.
- Safe startup without prior documents.

---

## 8. Complete Setup Commands and Configuration

```bash
# Install Python 3.10+ and create environment
python -m venv rag_env
source rag_env/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Configure OpenAI API Key
# Create file: OpenAI_API_Key.txt
# Paste your API key inside it (no spaces)

# Run server
cd policy_insurance_rag
python ui_server.py

# Access UI
http://localhost:5000/
```

## Configuration Management and Fallbacks

All critical system settings are managed dynamically via `settings.py`.  
Each configuration attempts to load from environment variables first, and if missing, uses a safe default fallback value.

---

### Configuration File: `settings.py`

### OpenAI API Key Path

- **Environment Variable:** `OPENAI_API_KEY_PATH`
- **Fallback Value:** `./OpenAI_API_Key.txt`
- **Description:**  
  Path to the text file containing the OpenAI API Key securely.

---

###  Upload Folder Path

- **Environment Variable:** `UPLOAD_FOLDER`
- **Fallback Value:** `app/data/Sample-Insurance Documents`
- **Description:**  
  Directory where uploaded insurance PDF documents are stored after user upload.

---

### ChromaDB Collection Name (Full Documents)

- **Environment Variable:** `CHROMA_DB_COLLECTION`
- **Fallback Value:** `policy_insurance_documents`
- **Description:**  
  Name of the ChromaDB collection used to store full document embeddings.

---

###  ChromaDB Collection Name (Parsed Nodes)

- **Environment Variable:** `CHROMA_DB_NODES_COLLECTION`
- **Fallback Value:** `policy_insurance_documents_nodes`
- **Description:**  
  Name of the ChromaDB collection used to store document node embeddings after parsing.

---

###  ChromaDB Storage Path

- **Environment Variable:** `CHROMA_DB_STORAGE_PATH`
- **Fallback Value:** `./chroma_storage`
- **Description:**  
  Filesystem directory where ChromaDB persists all vectors and metadata locally.

---

### Vector Database Type

- **Environment Variable:** `VECTOR_DB_TYPE`
- **Fallback Value:** `ChromaDB`
- **Description:**  
  Type of vector storage database being used (supports ChromaDB, FAISS extensibility in future).

---

### Important Behavior Notes:

-  If an environment variable is missing, system **automatically switches to fallback default values**.
-  No manual configuration needed for development mode setup.
-  Only production deployments need environment overrides for full custom control.
-  Secure OpenAI Key reading ensures no API key leakage inside code.

---

### Configuration File: `llama_settings.py`

**Location:** `/app/config/llama_settings.py`

This file handles the dynamic configuration for the LlamaIndex components.

**Key Configurable Settings:**

| Setting             | Description                                     | Fallback Default          |
|---------------------|-------------------------------------------------|---------------------------|
| Embedding Model     | How text is converted into embeddings           | `HuggingFaceEmbedding`    |
| Node Splitter       | Strategy to split documents into chunks         | `SentenceSplitter`        |
| Context Window      | Max input tokens to LLM                         | `3900`                    |
| Output Tokens       | Max tokens allowed for LLM output               | `512`                     |
| Chunk Overlap       | Overlap size between chunks                     | `100`                     |
| Chunk Size          | Number of tokens per chunk                      | `300`                     |

---

### JSON Configuration Reload via UI

The Policy Insurance RAG system supports **live configuration updates** through the interactive UI — without needing a backend restart.

This is done using a local `saved_config.json` file that stores all LLM-related dynamic settings such as:
- Embedding model
- Chunk size and overlap
- Sentence splitter type
- Context window and output length

---

### How It Works

1. **User Interaction via UI:**
   - Open the **Settings Canvas Panel** from the sidebar in the web UI.
   - Choose or update values like:
     - Embedding model (`OpenAIEmbedding` / `HuggingFaceEmbedding`)
     - Sentence splitter type
     - Context window (in tokens)
     - Output token limit
     - Chunk size and chunk overlap

2. **On Click “Update Configuration”:**
   - These settings are saved into a local `config.json` file inside the backend project directory.
   - Example path: `app/config/saved_config.jspn`

3. **Backend Execution:**
   - The Flask backend automatically triggers:
     ```python
     reload_settings(config)
     ```
   - This applies the new configuration values to:
     - `llama_index.core.Settings`
     - Embedding model
     - Node parser
     - Global prompt behavior

4. **Index Reset Warning:**
   - After configuration update, the system instructs the user to:
     Re-upload all documents  
     Because new embeddings need to be generated with the updated config.

---

### Example `saved_config.json`

```json
{
  "embeddingModel": "OpenAIEmbedding",
  "sentenceSplitter": "SemanticSplitterNodeParser",
  "contextWindow": 3900,
  "numOutput": 512,
  "chunkOverlap": 100,
  "chunkSize": 300
}
```

## 9. Search Evaluation

- Real-Time Evaluation:
  - FaithfulnessEvaluator
  - RelevancyEvaluator
  - CorrectnessEvaluator

- Offline Evaluation (LabelledRagDataset + RagEvaluatorPack):
  - Test full RAG flow using labeled datasets.

- **Tools:**
  - FaithfulnessEvaluator
  - RelevancyEvaluator
  - CorrectnessEvaluator
  - LabelledRagDataset
  - RagEvaluatorPack

---
