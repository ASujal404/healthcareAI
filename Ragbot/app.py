from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from groq import Groq
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = Flask(__name__)
CORS(app)

# Initialize embeddings model
print("Loading SentenceTransformer model...")
embeddings_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
print("SentenceTransformer loaded.")

# Initialize Pinecone client
PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
pinecone_index = None

if PINECONE_API_KEY:
    try:
        pc = Pinecone(api_key=PINECONE_API_KEY)
        # Verify index exists
        existing_indexes = [index.name for index in pc.list_indexes()]
        if "medical-chatbot" in existing_indexes:
            pinecone_index = pc.Index("medical-chatbot")
            print("Pinecone index 'medical-chatbot' loaded successfully.")
        else:
            print("WARNING: Pinecone index 'medical-chatbot' does not exist yet. Please run store_index.py if you have a valid Pinecone key.")
    except Exception as e:
        print(f"WARNING: Failed to connect to Pinecone: {e}")
else:
    print("WARNING: PINECONE_API_KEY is not set. Chatbot will run in fallback search mode.")

# Initialize Groq client
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
groq_client = None
if GROQ_API_KEY:
    try:
        groq_client = Groq(api_key=GROQ_API_KEY)
        print("Groq client initialized successfully.")
    except Exception as e:
        print(f"WARNING: Failed to initialize Groq: {e}")
else:
    print("WARNING: GROQ_API_KEY is not set.")

@app.route('/')
def index():
    """Serve the main chat interface"""
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    """
    Handle chat requests
    Expects JSON: {"message": "user question"}
    Returns JSON: {"response": "bot answer"}
    """
    try:
        data = request.get_json()
        user_message = data.get('message', '')
        
        if not user_message:
            return jsonify({"error": "No message provided"}), 400
        
        print(f"Received question: {user_message}")
        
        # Step 1: Retrieve context from Pinecone (if available)
        contexts = []
        if pinecone_index:
            try:
                # Embed query
                query_vector = embeddings_model.encode(user_message).tolist()
                
                # Query Pinecone
                results = pinecone_index.query(
                    vector=query_vector,
                    top_k=3,
                    include_metadata=True
                )
                
                for match in results.get("matches", []):
                    if "metadata" in match and "text" in match["metadata"]:
                        contexts.append(match["metadata"]["text"])
            except Exception as pinecone_err:
                print(f"Pinecone query error: {pinecone_err}")
                
        # Step 2: Call LLM (Groq)
        if groq_client:
            try:
                context_str = "\n\n".join(contexts) if contexts else "No additional medical context retrieved."
                system_prompt = (
                    "You are an expert medical AI assistant. Use the following context pieces of information "
                    "to answer the user's question. If you do not know the answer, say you do not know. "
                    "Always include a friendly disclaimer that this is AI-assisted diagnostic advice and "
                    "should be verified by a doctor.\n\n"
                    f"Context:\n{context_str}"
                )
                
                chat_completion = groq_client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message}
                    ],
                    model="llama-3.1-8b-instant",
                    temperature=0.3,
                    max_tokens=512
                )
                bot_response = chat_completion.choices[0].message.content
            except Exception as groq_err:
                print(f"Groq generation error: {groq_err}")
                bot_response = f"Sorry, I encountered an error generating a response from Groq: {groq_err}"
        else:
            # Local fallback response if Groq is not set up
            bot_response = (
                "Hello! This is a local mock response. To get real medical AI advice, "
                "please ensure your GROQ_API_KEY is configured in your .env file."
            )
            if contexts:
                bot_response += f"\n\nRetrieved context: {contexts[0][:200]}..."
        
        print(f"Generated response: {bot_response[:100]}...")
        return jsonify({
            "response": bot_response,
            "success": True
        })
        
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Error processing request: {str(e)}")
        print(f"Full traceback:\n{error_details}")
        
        return jsonify({
            "error": f"An error occurred: {str(e)}",
            "success": False
        }), 500

if __name__ == '__main__':
    print("Starting Medical Chatbot on port 5000...")
    app.run(debug=True, host='0.0.0.0', port=5000)
