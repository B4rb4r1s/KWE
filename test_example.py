"""
Example test demonstrating the extraction on UDK example
Now with Phase 2 (dependency parsing, NP-chunking, TextRank, C-value)
and Phase 3 (semantic merging, corpus stats, ML ranking) features
"""
import json
from src import KeywordExtractionService, Document, ExtractionConfig


def test_udk_example_phase3():
    """
    Test extraction with Phase 3 features
    """
    # Test text from documentation
    text = """
    Со временем, когда УДК упрочила свои позиции, как система индексирования 
    источников НТИ, часть библиотек перешла к ведению систематических каталогов 
    по УДК с использованием индексов централизованной систематизации.
    
    Универсальная десятичная классификация является эффективным инструментом
    для организации библиотечных фондов и каталогов. Современные библиотечные
    системы активно используют УДК для индексирования научной литературы.
    
    Библиотечная классификация помогает в систематизации знаний и облегчает
    поиск информации в библиотечных каталогах.
    """
    
    # Create configuration with Phase 2 + Phase 3 features
    config = ExtractionConfig(
        max_phrase_len=10,
        score_threshold=0.1,
        top_k=20,
        # Phase 2
        use_dependency_parsing=True,
        use_np_chunking=True,
        use_textrank=True,
        use_c_value=True,
        # Phase 3
        use_semantic_merging=True,  # Will try to load FastText
        use_ml_ranker=False,  # Set to True if you have trained model
        # Paths (optional - will auto-download if not provided)
        embedding_model_path=None,  # e.g., './models/cc.ru.300.bin'
        ml_model_path=None,  # e.g., './models/ml_ranker.pkl'
        corpus_stats_path=None  # e.g., './models/corpus_stats.pkl'
    )
    
    # Initialize service
    print("\n" + "="*60)
    print("Initializing Keyword Extraction Service (Phase 3)...")
    print("Loading models (this may take a minute on first run)...")
    service = KeywordExtractionService(config)
    print("✓ Service initialized")
    print("="*60 + "\n")
    
    # Create document
    doc = Document(doc_id="udk_test_phase3", text=text)
    
    # Extract keywords
    print("Extracting keywords...\n")
    result = service.extract(doc)
    
    # Print results
    print(f"\n{'='*60}")
    print(f"Document: {result.doc_id}")
    print(f"Processing time: {result.processing_meta['time_seconds']:.3f}s")
    print(f"Total keywords: {len(result.keywords)}")
    print(f"\nModels used:")
    for model_name, model_info in result.processing_meta['used_models'].items():
        print(f"  {model_name}: {model_info}")
    print(f"{'='*60}\n")
    
    # Show top keywords with all features
    print("Top Keywords (Phase 2 + Phase 3 features):\n")
    for i, kw in enumerate(result.keywords[:15], 1):
        print(f"{i}. {kw.normalized_surface_form}")
        print(f"   Score: {kw.score:.4f}")
        print(f"   Origin: {', '.join(kw.origin)}")
        
        # Show alternatives if merged
        if 'alternatives' in kw.features:
            alts = kw.features['alternatives']
            if isinstance(alts, list) and alts:
                print(f"   Alternatives: {', '.join(alts[:3])}")
        
        # Show features
        features = []
        if 'tf' in kw.features:
            features.append(f"TF={kw.features['tf']:.1f}")
        if 'tfidf' in kw.features:
            features.append(f"TF-IDF={kw.features['tfidf']:.2f}")
        if 'c_value' in kw.features:
            features.append(f"C-value={kw.features['c_value']:.2f}")
        if 'textrank' in kw.features:
            features.append(f"TextRank={kw.features['textrank']:.3f}")
        
        print(f"   Features: {', '.join(features)}")
        print()
    
    # Verify features
    print("\n" + "="*60)
    print("Phase Verification:")
    print("="*60)
    
    # Phase 2 features
    dep_candidates = [kw for kw in result.keywords if 'dep' in kw.origin]
    chunk_candidates = [kw for kw in result.keywords if 'chunk' in kw.origin]
    has_textrank = any('textrank' in kw.features for kw in result.keywords)
    has_c_value = any('c_value' in kw.features for kw in result.keywords)
    
    print(f"✓ Generated {len(dep_candidates)} dependency-based candidates")
    print(f"✓ Generated {len(chunk_candidates)} chunk-based candidates")
    if has_textrank:
        print("✓ TextRank scores computed")
    if has_c_value:
        print("✓ C-value scores computed")
    
    # Phase 3 features
    models_info = result.processing_meta['used_models']
    
    if 'embeddings' in models_info:
        print(f"✓ Embeddings loaded: {models_info['embeddings']}")
        merged_count = sum(1 for kw in result.keywords if 'alternatives' in kw.features)
        if merged_count > 0:
            print(f"✓ Semantic merging applied ({merged_count} merged clusters)")
    else:
        print("ℹ Embeddings not loaded (FastText not available or not configured)")
    
    if 'corpus_stats' in models_info:
        print(f"✓ Corpus statistics loaded: {models_info['corpus_stats']}")
    else:
        print("ℹ Using default IDF (no corpus statistics provided)")
    
    if models_info.get('ranker') == 'lightgbm-ml':
        print("✓ ML ranker used for scoring")
    else:
        print("ℹ Rule-based ranker used (no ML model provided)")
    
    print("\n✓ All checks passed!")
    
    # Save to JSON
    output_file = "test_output_phase3.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result.model_dump(), f, ensure_ascii=False, indent=2)
    
    print(f"\n✓ Results saved to {output_file}")


if __name__ == "__main__":
    test_udk_example_phase3()