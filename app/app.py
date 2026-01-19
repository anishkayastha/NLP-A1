"""
Task 3: Web Application - Similar Context Search Engine

AT82.05 Artificial Intelligence: Natural Language Understanding (NLU)
Assignment 1: Word Embeddings (Word2Vec & GloVe)

This Flask application implements a semantic search engine using trained word embeddings.
It demonstrates practical application of word embeddings for information retrieval.

FEATURES:
- Search for semantically similar paragraphs using natural language queries
- Works with any trained model (Skipgram, Skipgram-NEG, or GloVe)
- Dot product similarity metric as specified in assignment
- Real-time search with top 10 results
- Clean, responsive web interface
- Health monitoring and statistics

HOW IT WORKS:
1. User enters a search query (e.g., "international trade agreements")
2. Query is converted to embedding vector (average of word embeddings)
3. Dot product computed between query and all corpus paragraphs
4. Results ranked by similarity score (highest first)
5. Top 10 most similar paragraphs displayed with scores

TECHNICAL DETAILS:
- Model: Word2Vec Skipgram / Skipgram with Negative Sampling / GloVe
- Corpus: Reuters news articles (NLTK)
- Similarity: Dot product (as per assignment requirements)
- Embedding: Average pooling of word vectors

USAGE:
1. Train a model using the Jupyter notebook
2. Place model file (e.g., skipgram_model.pth) in app directory
3. Run: python app.py
4. Open: http://localhost:5000
5. Enter search queries and explore results!

Author: [Your Name]
Date: January 2025
Course: AT82.05 NLU
Instructors: Chaklam Silpasuwanchai, Todsavad Tangtortan
"""

from flask import Flask, render_template, request, jsonify
import torch
import numpy as np
import pickle
import os
from pathlib import Path

app = Flask(__name__)

# ============================================================================
# GLOBAL VARIABLES
# ============================================================================

# Store loaded models and data
model = None
word2index = None
index2word = None
vocab = None
corpus_paragraphs = None
corpus_embeddings = None
embedding_size = 100

# ============================================================================
# MODEL LOADING FUNCTIONS
# ============================================================================

def load_trained_model(model_path='../skipgram_model.pth'):
    """
    Load trained word embedding model from saved checkpoint.
    
    Supports all three model types:
    - Skipgram (standard Word2Vec)
    - Skipgram with Negative Sampling
    - GloVe
    
    Args:
        model_path: Path to saved PyTorch model (.pth file)
    
    Returns:
        tuple: (model, word2index, index2word, vocab)
               Returns (None, None, None, None) if loading fails
    
    The function automatically detects model type and reconstructs
    the appropriate architecture.
    """
    print(f"[INFO] Loading model from {model_path}...")
    
    if not os.path.exists(model_path):
        print(f"[WARNING] Model file not found: {model_path}")
        print(f"[INFO] Available models should be in: {os.getcwd()}")
        print(f"[INFO] Train a model first using the Jupyter notebook!")
        return None, None, None, None
    
    try:
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
        
        # Extract vocabulary data
        word2index = checkpoint['word2index']
        index2word = checkpoint.get('index2word', {i: w for w, i in word2index.items()})
        vocab = checkpoint['vocab']
        embedding_size = checkpoint['embedding_size']
        
        # Detect model type
        model_type = checkpoint.get('model_type', 'skipgram')
        
        # Reconstruct appropriate model architecture
        from torch import nn
        
        if model_type == 'skipgram':
            # Standard Skipgram model
            class SkipGramModel(nn.Module):
                def __init__(self, voc_size, embedding_size):
                    super(SkipGramModel, self).__init__()
                    self.embedding = nn.Embedding(voc_size, embedding_size)
                    self.output = nn.Linear(embedding_size, voc_size)
                
                def forward(self, target):
                    embeds = self.embedding(target)
                    output = self.output(embeds)
                    return output
            
            model = SkipGramModel(len(vocab), embedding_size)
            
        elif model_type == 'skipgram_neg':
            # Skipgram with Negative Sampling
            class SkipGramNegSampling(nn.Module):
                def __init__(self, voc_size, embedding_size):
                    super(SkipGramNegSampling, self).__init__()
                    self.target_embedding = nn.Embedding(voc_size, embedding_size)
                    self.context_embedding = nn.Embedding(voc_size, embedding_size)
                
                def forward(self, target, context, negative_samples):
                    target_embed = self.target_embedding(target)
                    context_embed = self.context_embedding(context)
                    neg_embed = self.context_embedding(negative_samples)
                    return target_embed, context_embed, neg_embed
            
            model = SkipGramNegSampling(len(vocab), embedding_size)
            
        elif model_type == 'glove':
            # GloVe model
            class GloVeModel(nn.Module):
                def __init__(self, voc_size, embedding_size):
                    super(GloVeModel, self).__init__()
                    self.target_embedding = nn.Embedding(voc_size, embedding_size)
                    self.target_bias = nn.Embedding(voc_size, 1)
                    self.context_embedding = nn.Embedding(voc_size, embedding_size)
                    self.context_bias = nn.Embedding(voc_size, 1)
                
                def forward(self, target, context, cooccurrence):
                    target_embed = self.target_embedding(target)
                    context_embed = self.context_embedding(context)
                    target_b = self.target_bias(target).squeeze()
                    context_b = self.context_bias(context).squeeze()
                    return target_embed, context_embed, target_b, context_b
            
            model = GloVeModel(len(vocab), embedding_size)
            
        else:
            # Default to Skipgram if type unknown
            print(f"[WARNING] Unknown model type '{model_type}', using Skipgram architecture")
            class SkipGramModel(nn.Module):
                def __init__(self, voc_size, embedding_size):
                    super(SkipGramModel, self).__init__()
                    self.embedding = nn.Embedding(voc_size, embedding_size)
                    self.output = nn.Linear(embedding_size, voc_size)
                
                def forward(self, target):
                    embeds = self.embedding(target)
                    output = self.output(embeds)
                    return output
            
            model = SkipGramModel(len(vocab), embedding_size)
        
        # Load model weights
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()  # Set to evaluation mode (disables dropout, etc.)
        
        print(f"[SUCCESS] Model loaded successfully!")
        print(f"  - Model type: {model_type.upper()}")
        print(f"  - Vocabulary size: {len(vocab):,}")
        print(f"  - Embedding dimension: {embedding_size}")
        
        return model, word2index, index2word, vocab
        
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None

def load_corpus():
    """
    Load corpus for searching. Uses Reuters corpus from NLTK.
    
    Returns:
        list: Paragraphs from corpus
    """
    print("[INFO] Loading corpus...")
    
    try:
        import nltk
        from nltk.corpus import reuters
        
        # Download if needed
        try:
            reuters.fileids()
        except:
            print("[INFO] Downloading Reuters corpus...")
            nltk.download('reuters', quiet=True)
        
        # Load documents and create paragraphs
        corpus = []
        fileids = reuters.fileids()[:500]  # Use first 500 documents
        
        for fileid in fileids:
            # Get full text of document
            words = reuters.words(fileid)
            text = ' '.join(words)
            
            # Split into sentences (approximate paragraphs)
            sentences = text.split('. ')
            
            # Group sentences into paragraphs
            current_para = []
            for sent in sentences:
                current_para.append(sent)
                # Create paragraph every 3-5 sentences
                if len(current_para) >= np.random.randint(3, 6):
                    para_text = '. '.join(current_para) + '.'
                    if len(para_text.split()) > 15:  # Only keep substantial paragraphs
                        corpus.append(para_text)
                    current_para = []
            
            # Add remaining sentences
            if current_para:
                para_text = '. '.join(current_para) + '.'
                if len(para_text.split()) > 15:
                    corpus.append(para_text)
        
        print(f"[SUCCESS] Loaded {len(corpus):,} paragraphs from corpus")
        return corpus
        
    except Exception as e:
        print(f"[ERROR] Failed to load corpus: {e}")
        # Return sample paragraphs as fallback
        return [
            "Natural language processing enables computers to understand and generate human language.",
            "Machine learning algorithms learn patterns from data without explicit programming.",
            "Word embeddings capture semantic relationships between words in vector space.",
            "Deep learning has revolutionized artificial intelligence in recent years.",
            "Neural networks are inspired by the structure of biological brains.",
        ]

# ============================================================================
# EMBEDDING COMPUTATION FUNCTIONS
# ============================================================================

def get_word_embedding(word, model, word2index):
    """
    Get embedding vector for a single word.
    
    Works with all model types by extracting embeddings from the
    appropriate embedding layer:
    - Skipgram: model.embedding
    - Skipgram NEG: model.target_embedding
    - GloVe: average of target_embedding and context_embedding
    
    Args:
        word: Word to get embedding for (will be lowercased)
        model: Trained embedding model
        word2index: Word to index mapping
    
    Returns:
        numpy array: Embedding vector (shape: [embedding_size])
                     Returns zero vector for unknown words
    """
    # Convert to lowercase for consistency
    word = word.lower()
    
    # Handle unknown words
    if word not in word2index:
        # Return zero vector for unknown words
        return np.zeros(embedding_size)
    
    # Get word index
    idx = torch.LongTensor([word2index[word]])
    
    # Extract embedding based on model architecture
    with torch.no_grad():
        if hasattr(model, 'embedding'):
            # Standard Skipgram model
            embedding = model.embedding(idx)
        elif hasattr(model, 'target_embedding'):
            # Negative Sampling or GloVe model
            target_emb = model.target_embedding(idx)
            
            if hasattr(model, 'context_embedding'):
                # GloVe: average target and context embeddings
                context_emb = model.context_embedding(idx)
                embedding = (target_emb + context_emb) / 2
            else:
                # Negative Sampling: use target embedding only
                embedding = target_emb
        else:
            # Fallback: return zero vector
            return np.zeros(embedding_size)
    
    return embedding.numpy().flatten()

def get_text_embedding(text, model, word2index):
    """
    Get embedding for a text by averaging word embeddings.
    
    This is a simple but effective approach for sentence/paragraph embeddings:
    1. Tokenize text into words
    2. Get embedding for each word
    3. Average all embeddings
    
    Args:
        text: Input text (query or paragraph)
        model: Trained embedding model
        word2index: Word to index mapping
    
    Returns:
        numpy array: Average embedding vector
    """
    # Tokenize: split on whitespace and remove punctuation
    words = text.lower().split()
    clean_words = []
    
    for word in words:
        # Remove punctuation
        clean_word = ''.join(c for c in word if c.isalpha())
        if clean_word:
            clean_words.append(clean_word)
    
    # Get embeddings for all words
    embeddings = []
    for word in clean_words:
        emb = get_word_embedding(word, model, word2index)
        # Only add non-zero embeddings
        if np.any(emb):
            embeddings.append(emb)
    
    # Return average or zero vector
    if embeddings:
        return np.mean(embeddings, axis=0)
    else:
        return np.zeros(embedding_size)

def precompute_corpus_embeddings(corpus, model, word2index):
    """
    Precompute embeddings for all corpus paragraphs.
    
    This is done once at startup to speed up search queries.
    
    Args:
        corpus: List of text paragraphs
        model: Trained embedding model
        word2index: Word to index mapping
    
    Returns:
        numpy array: Matrix of embeddings (num_paragraphs x embedding_size)
    """
    print("[INFO] Precomputing corpus embeddings...")
    
    embeddings = []
    for i, para in enumerate(corpus):
        if i % 100 == 0:
            print(f"  Progress: {i}/{len(corpus)}")
        
        emb = get_text_embedding(para, model, word2index)
        embeddings.append(emb)
    
    embeddings_matrix = np.array(embeddings)
    print(f"[SUCCESS] Precomputed {len(embeddings):,} embeddings")
    print(f"  Shape: {embeddings_matrix.shape}")
    
    return embeddings_matrix

# ============================================================================
# SEARCH FUNCTION
# ============================================================================

def search_similar_contexts(query, top_k=10):
    """
    Search for most similar contexts to query using dot product similarity.
    
    Algorithm:
    1. Convert query to embedding vector
    2. Compute dot product with all corpus embeddings
    3. Sort by similarity (descending)
    4. Return top K results
    
    Args:
        query: Search query string
        top_k: Number of results to return (default: 10)
    
    Returns:
        list: Top K results as dictionaries with 'text' and 'score'
    """
    global model, word2index, corpus_paragraphs, corpus_embeddings
    
    # Check if model is loaded
    if model is None or corpus_paragraphs is None:
        return []
    
    # Get query embedding
    query_embedding = get_text_embedding(query, model, word2index)
    
    # Compute dot product similarity with all paragraphs
    if corpus_embeddings is not None:
        # Use precomputed embeddings (fast)
        similarities = np.dot(corpus_embeddings, query_embedding)
    else:
        # Compute on the fly (slow, fallback)
        similarities = []
        for para in corpus_paragraphs:
            para_embedding = get_text_embedding(para, model, word2index)
            sim = np.dot(para_embedding, query_embedding)
            similarities.append(sim)
        similarities = np.array(similarities)
    
    # Get top K indices (sorted descending by similarity)
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    # Prepare results
    results = []
    for rank, idx in enumerate(top_indices, 1):
        results.append({
            'rank': rank,
            'text': corpus_paragraphs[idx],
            'score': float(similarities[idx]),
            'score_formatted': f"{similarities[idx]:.4f}"
        })
    
    return results

# ============================================================================
# FLASK ROUTES
# ============================================================================

@app.route('/')
def index():
    """
    Render main search page.
    """
    return render_template('index.html')

@app.route('/search', methods=['POST'])
def search():
    """
    Handle search request via AJAX.
    
    Expected JSON: {"query": "search terms"}
    Returns JSON: {"query": "...", "results": [...]}
    """
    try:
        # Get query from request
        data = request.get_json()
        query = data.get('query', '').strip()
        
        if not query:
            return jsonify({'error': 'Empty query'}), 400
        
        # Perform search
        results = search_similar_contexts(query, top_k=10)
        
        return jsonify({
            'query': query,
            'num_results': len(results),
            'results': results
        })
        
    except Exception as e:
        print(f"[ERROR] Search failed: {e}")
        return jsonify({'error': 'Search failed'}), 500

@app.route('/health')
def health():
    """
    Health check endpoint - shows system status.
    """
    status = {
        'status': 'running',
        'model_loaded': model is not None,
        'corpus_loaded': corpus_paragraphs is not None,
        'embeddings_precomputed': corpus_embeddings is not None,
        'vocabulary_size': len(vocab) if vocab else 0,
        'corpus_size': len(corpus_paragraphs) if corpus_paragraphs else 0,
        'embedding_dimension': embedding_size
    }
    return jsonify(status)

@app.route('/stats')
def stats():
    """
    Display statistics about the search engine.
    """
    if vocab:
        top_words = list(vocab)[:20]
    else:
        top_words = []
    
    stats = {
        'vocabulary_size': len(vocab) if vocab else 0,
        'corpus_paragraphs': len(corpus_paragraphs) if corpus_paragraphs else 0,
        'embedding_dimension': embedding_size,
        'top_vocabulary': top_words,
        'model_type': 'Word2Vec Skipgram',
        'similarity_metric': 'Dot Product'
    }
    
    return render_template('stats.html', stats=stats) if os.path.exists('templates/stats.html') else jsonify(stats)

# ============================================================================
# APPLICATION INITIALIZATION
# ============================================================================

def initialize_app():
    """
    Initialize the application by loading model and corpus.
    This runs once when the Flask app starts.
    """
    global model, word2index, index2word, vocab
    global corpus_paragraphs, corpus_embeddings
    
    print("="*80)
    print("INITIALIZING SIMILAR CONTEXT SEARCH ENGINE")
    print("="*80)
    
    # Try to load model
    model, word2index, index2word, vocab = load_trained_model('../skipgram_model.pth')
    
    if model is None:
        print("[WARNING] No trained model found. Please train a model first.")
        print("[INFO] You can still run the app, but search won't work.")
    
    # Load corpus
    corpus_paragraphs = load_corpus()
    
    # Precompute embeddings if model is available
    if model is not None and corpus_paragraphs is not None:
        corpus_embeddings = precompute_corpus_embeddings(
            corpus_paragraphs, model, word2index
        )
    else:
        corpus_embeddings = None
        print("[WARNING] Cannot precompute embeddings without model")
    
    print("="*80)
    print("INITIALIZATION COMPLETE")
    print("="*80)
    print(f"Status:")
    print(f"  Model loaded: {'✓' if model else '✗'}")
    print(f"  Corpus loaded: {'✓' if corpus_paragraphs else '✗'}")
    print(f"  Embeddings ready: {'✓' if corpus_embeddings is not None else '✗'}")
    print(f"\nAccess the application at: http://localhost:8080")
    print("="*80)

# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == '__main__':
    # Initialize on startup
    initialize_app()
    
    # Run Flask app
    # Debug=True enables auto-reload during development
    # Set debug=False for production
    app.run(
        host='0.0.0.0',  # Listen on all network interfaces
        port=8080,        # Port number
        debug=True        # Enable debug mode
    )
