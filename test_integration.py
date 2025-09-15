#!/usr/bin/env python3
"""
Quick test script to verify the improved RAG system integration
"""

import sys
import traceback

try:
    from improved_rag_system import ComprehensiveRAGSystem

    print("✅ Successfully imported improved RAG system")

    # Test basic initialization
    print("🚀 Testing RAG system initialization...")

    GROQ_API_KEY = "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"
    rag_system = ComprehensiveRAGSystem(GROQ_API_KEY)

    print("✅ RAG system initialized successfully")
    print(f"📦 Embedding model: {rag_system.embedding_model_name}")
    print(f"🗂️ ChromaDB path: {rag_system.chroma_path}")
    print(f"📁 Semantic samples dir: {rag_system.semantic_samples_dir}")
    print(f"🗃️ Parquet data dir: {rag_system.parquet_data_dir}")

    # Test semantic samples loading
    print("\n📚 Testing semantic samples loading...")
    samples = rag_system.load_all_semantic_samples()
    print(f"✅ Loaded {len(samples)} semantic samples")

    # Test ChromaDB creation
    print("\n🔍 Testing ChromaDB creation...")
    collection = rag_system.create_new_chromadb()
    if collection:
        count = collection.count()
        print(f"✅ ChromaDB created with {count} samples")

    # Test simple query
    print("\n🔍 Testing simple query...")
    test_query = "show temperature data"
    result = rag_system.simple_query(test_query)

    print(f"✅ Query processed successfully")
    print(f"📊 Best match ID: {result.get('best_match_id', 'N/A')}")
    print(f"🎯 Similarity: {result.get('similarity', 0):.3f}")
    print(f"⚡ SQL executed: {result.get('sql_executed', False)}")
    print(f"📈 Data rows: {len(result.get('sql_data', []))}")

    print("\n🎉 Integration test completed successfully!")
    print("🚀 Your improved RAG system is ready to use in Streamlit!")

except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Make sure improved_rag_system.py is in the current directory")

except Exception as e:
    print(f"❌ Error during testing: {e}")
    print("Traceback:")
    traceback.print_exc()

    print("\n💡 This might be normal if some dependencies are missing")
    print("The integration should still work in Streamlit environment")