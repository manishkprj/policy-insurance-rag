import os
import shutil
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import nest_asyncio
from app.config import llama_settings
from app.config.settings import AppConfig
from app.service.rag_service import initialize_rag_pipeline, query_response
from app.loader.document_loader import load_documents
from app.parser.node_parser import parse_documents
from app.vector_store.storage_service_manager import StorageServiceManager
from app.vector_store.vector_store_index import build_vector_index, load_existing_vector_index
from app.vector_store.chromadb_service import ChromaDBService
from app.reranker.reranker import build_reranker
from app.query_engine.query_engine_builder import build_query_engine
from app.cache.cache_manager import clear_cache
from app.config.llama_settings import initialize_llm_global_settings, reload_settings

# Apply asyncio patch
nest_asyncio.apply()

query_engine = None

# Flask app setup
app = Flask(__name__, static_folder="ui/static", template_folder="ui/templates")

# Ensure upload folder exists
UPLOAD_FOLDER = AppConfig.getDocumentFolder()
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


def initialize_server_startup():
    """
    Initialize server settings, cache, and load data on startup.
    """
    initialize_llm_global_settings()

    # Try to load saved user configuration at startup
    try:
        saved_config_path = os.path.join('app', 'config', 'saved_config.json')
        if os.path.exists(saved_config_path):
            with open(saved_config_path, 'r') as f:
                import json
                saved_config = json.load(f)
            reload_settings(saved_config)
            print("✅ Loaded saved configuration on startup.")
    except Exception as load_error:
        print(f"⚠️ Warning: Failed to load saved configuration: {load_error}")

    clear_cache()
    load_existing_uploaded_files()

def process_uploaded_files():
    global query_engine

    chroma_service = StorageServiceManager(collection_name=AppConfig.getChromaDbCollectionName(), persist_path=AppConfig.getChromaDbStoragePath())
    collection = chroma_service.get_collection()
    existing_documents = collection.count()
    index = None
    if existing_documents > 0:
        index = load_existing_vector_index()
        chroma_node_service = StorageServiceManager(collection_name=AppConfig.getChromaDbCollectionNameForNodes(), persist_path=AppConfig.getChromaDbStoragePath())
        documents = chroma_node_service.load_documents()
        print(f"✅ {existing_documents} vectors already exist in ChromaDB. Skipping reindexing.")
        query_engine = initialize_rag_pipeline(query_engine_input=None, index = index, nodes = documents, engine_types=["context_retrieval", "summary"])
    else:
        documents = load_documents(input_dir=UPLOAD_FOLDER)
        nodes = parse_documents(documents)
        index = build_vector_index(nodes)
        query_engine = initialize_rag_pipeline(query_engine_input=None, index = index, nodes = documents, engine_types=["context_retrieval", "summary"])
        print("✅ New documents parsed and indexed.")

    # Always reinitialize the RAG pipeline based on dynamic engine types
    
    print("✅ Query engine (Router or Single) initialized successfully.")

def load_existing_uploaded_files():
    global query_engine

    process_uploaded_files()

initialize_server_startup()

@app.route('/')
def index():
    """
    Serve the main chat UI.
    """
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_files():
    """
    Handle multiple PDF file uploads and trigger reindexing.
    """
    if 'files' not in request.files:
        return jsonify({'error': 'No files part in the request'}), 400

    files = request.files.getlist('files')
    saved_files = []
    
    for file in files:
        if file.filename == '':
            continue
        filename = secure_filename(file.filename)
        file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))
        saved_files.append(filename)

    # Rebuild index after uploading new files
    chroma_service = StorageServiceManager(collection_name= AppConfig.getChromaDbCollectionName(), persist_path=AppConfig.getChromaDbStoragePath())
    chroma_service.clear_collection()
    clear_cache()
    process_uploaded_files()

    return jsonify({'message': f'{len(saved_files)} files uploaded and indexed successfully!', 'files': saved_files})

@app.route('/query', methods=['POST'])
def handle_query():
    """
    Handle user chat message and return model response including retrieved nodes.
    """
    global query_engine

    if query_engine is None:
        return jsonify({'error': 'No documents indexed yet. Please upload documents first.'}), 400

    data = request.get_json()
    user_input = data.get('message', '')

    if not user_input:
        return jsonify({'error': 'Empty message received'}), 400

    response = query_response(user_input, query_engine= query_engine)
    retrieved_nodes = response['retrieved_nodes']
    serialized_nodes = []

    for node_with_score in retrieved_nodes:
        node_obj = node_with_score.node

        node_info = {
            "text": node_obj.get_content() if hasattr(node_obj, "get_content") else "",
            "score": node_with_score.score,
            "metadata": node_obj.metadata if hasattr(node_obj, "metadata") else {}
        }
        serialized_nodes.append(node_info)

    # Step 3: Return clean response
    return jsonify({
        'response': response['answer'],
        'retrieved_nodes': serialized_nodes
    })

@app.route('/update_config', methods=['POST'])
def update_config():
    """
    Handle configuration updates from the frontend.
    """
    try:
        config_data = request.get_json()

        # Apply dynamic settings reload
        
        reload_settings(config_data)
        print("✅ Configuration updated and settings reloaded.")

        # Save configuration to a JSON file
        try:
            config_save_path = os.path.join('app', 'config', 'saved_config.json')
            with open(config_save_path, 'w') as f:
                import json
                json.dump(config_data, f, indent=4)
            print(f"✅ Configuration saved to {config_save_path}.")
        except Exception as save_error:
            print(f"⚠️ Warning: Failed to save configuration: {save_error}")

        return jsonify({'message': 'Configuration updated successfully! Please upload files again to apply new settings.'}), 200
    except Exception as e:
        print("❌ Error updating configuration:", str(e))
        return jsonify({'error': 'Failed to update configuration'}), 500

@app.route('/get_config', methods=['GET'])
def get_config():
    """
    Fetch the currently saved configuration.
    """
    try:
        config_save_path = os.path.join('app', 'config', 'saved_config.json')
        if os.path.exists(config_save_path):
            with open(config_save_path, 'r') as f:
                import json
                saved_config = json.load(f)
            return jsonify(saved_config), 200
        else:
            return jsonify({'error': 'No saved configuration found.'}), 404
    except Exception as e:
        print("❌ Error fetching configuration:", str(e))
        return jsonify({'error': 'Failed to fetch configuration'}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
