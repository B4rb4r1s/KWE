#!/usr/bin/env python3
"""
SQLite Database Processor for Keyword Extraction

Processes articles from cyberleninka.db:
- Reads full_text field from articles table
- Cleans text from PDF extraction artifacts (formulas, symbols, metadata)
- Extracts keywords using KWE pipeline
- Saves results to JSON files

=== DEPENDENCIES ===

Install all required packages:
    pip install -r requirements.txt

Key dependencies:
    - pydantic >= 2.5.0
    - pydantic-settings >= 2.1.0
    - pymorphy3 >= 2.0.2
    - stanza >= 1.11.0
    - networkx >= 3.2.1
    - torch >= 2.5.0
    - numpy, scipy, scikit-learn

Before first run, download Stanza Russian model:
    python -c "import stanza; stanza.download('ru')"

=== USAGE ===

Basic usage (process all articles):
    python3 db-processor.py --db ./cyberleninka.db --output ./results

Process first 10 articles (for testing):
    python3 db-processor.py --db ./cyberleninka.db --limit 10 -v

Process with custom keyword limit:
    python3 db-processor.py --db ./cyberleninka.db --top-k 20

Batch processing (with offset):
    python3 db-processor.py --db ./cyberleninka.db --limit 100 --offset 0
    python3 db-processor.py --db ./cyberleninka.db --limit 100 --offset 100
    ...

Reprocess existing results:
    python3 db-processor.py --db ./cyberleninka.db --no-skip

=== OUTPUT ===

Results are saved as JSON files: {output_dir}/{slug}.json

Each JSON contains:
{
    "doc_id": "article-slug",
    "keywords": [
        {
            "surface_form": "ключевое слово",
            "normalized_surface_form": "...",
            "score": 0.85,
            "features": {...}
        },
        ...
    ],
    "processing_meta": {...},
    "metadata": {
        "article_id": 123,
        "title": "...",
        "original_length": 30000,
        "cleaned_length": 25000
    }
}

=== TEXT CLEANING ===

The TextCleaner class removes:
- PDF formula artifacts (mathematical expressions rendered as Cyrillic)
- Journal headers and metadata (УДК, DOI, email addresses)
- References section (Литература, References)
- Multiple whitespace and formatting issues

To customize cleaning, modify TextCleaner class or its parameters.
"""

import sqlite3
import argparse
import re
import json
from pathlib import Path
from typing import Optional, List, Tuple
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Import KWE components
from src.service import KeywordExtractionService
from src.config import ExtractionConfig
from src.types import Document


class TextCleaner:
    """Clean text from PDF extraction artifacts"""

    # Patterns for formula artifacts (Cyrillic substitutions for Latin math symbols)
    FORMULA_PATTERNS = [
        # Variables with parentheses: х(г), и(г), п(г) etc.
        (r'[хуzпин]\([а-яА-Яa-zA-Z0-9,\s]+\)', ''),

        # Subscript/superscript artifacts: x1, x2, xn, etc. rendered oddly
        (r'[а-яА-Я]\d+(?:\s*[,]\s*[а-яА-Я]\d+)+', ''),

        # Differential equations artifacts: dx/dt rendered as "йх/йг"
        (r'й[а-яА-Я]/й[а-яА-Я]', ''),

        # Integral signs and summation artifacts
        (r'[∫∑∏]+', ''),

        # Greek letters rendered incorrectly
        (r'[αβγδεζηθικλμνξπρστυφχψω]+', ''),

        # Mathematical operators artifacts
        (r'[≤≥≠≈∈∉⊂⊃∪∩]+', ''),

        # Vector/matrix notation artifacts: (x1, x2, ..., xn)^T
        (r'\([а-яА-Яa-zA-Z0-9,\s\.]+\)\s*[TтТ]', ''),

        # Equation references: (1), (2), etc. at line boundaries
        (r'(?:^|\s)\(\d+\)(?:\s|$)', ' '),

        # Formula blocks with mixed Cyrillic/Latin (heuristic)
        (r'[а-яА-Я]+\s*[=<>≤≥]\s*[а-яА-Я0-9\(\)\+\-\*\/\^]+', ''),

        # Lonely mathematical symbols
        (r'\s[=<>+\-\*/^]\s', ' '),

        # Broken words with numbers in middle
        (r'\b[а-яА-Я]+\d+[а-яА-Я]+\b', ''),
    ]

    # Patterns for metadata/headers to remove
    METADATA_PATTERNS = [
        # Journal headers
        (r'ВЕСТНИК\s+[А-Я\s]+УНИВЕРСИТЕТА.*?(?=\n\n|\Z)', '', re.DOTALL | re.IGNORECASE),

        # DOI references
        (r'doi:\s*[\d\.\/\w\-]+', ''),

        # UDC/BBK codes
        (r'УДК\s*[\d\.\,\s]+', ''),
        (r'ББК\s*[\d\.\,\s]+', ''),

        # Email addresses
        (r'[\w\.\-]+@[\w\.\-]+\.\w+', ''),

        # URLs
        (r'https?://\S+', ''),

        # Page numbers
        (r'(?:^|\s)С\.\s*\d+[-–]\d+(?:\s|$)', ' '),

        # Citation info
        (r'Для\s+цитирования:.*?(?=\n\n|\Z)', '', re.DOTALL),

        # References section (at end)
        (r'\n\s*(?:Литература|Список\s+литературы|References)\s*\n.*', '', re.DOTALL | re.IGNORECASE),
    ]

    # Patterns for cleaning whitespace
    WHITESPACE_PATTERNS = [
        # Multiple spaces
        (r'[ \t]+', ' '),

        # Multiple newlines
        (r'\n{3,}', '\n\n'),

        # Spaces before punctuation
        (r'\s+([.,;:!?])', r'\1'),

        # Leading/trailing whitespace per line
        (r'^\s+', '', re.MULTILINE),
        (r'\s+$', '', re.MULTILINE),
    ]

    def __init__(self, remove_formulas: bool = True, remove_metadata: bool = True,
                 remove_references: bool = True):
        """
        Initialize text cleaner

        Args:
            remove_formulas: Remove formula artifacts
            remove_metadata: Remove journal headers, DOI, etc.
            remove_references: Remove references section
        """
        self.remove_formulas = remove_formulas
        self.remove_metadata = remove_metadata
        self.remove_references = remove_references

    def clean(self, text: str) -> str:
        """
        Clean text from artifacts

        Args:
            text: Raw text from PDF extraction

        Returns:
            Cleaned text
        """
        if not text:
            return ""

        result = text

        # Remove metadata/headers
        if self.remove_metadata:
            for pattern in self.METADATA_PATTERNS:
                if len(pattern) == 2:
                    pat, repl = pattern
                    flags = 0
                elif len(pattern) == 3:
                    pat, repl, flags = pattern
                else:
                    continue
                result = re.sub(pat, repl, result, flags=flags)

        # Remove formula artifacts
        if self.remove_formulas:
            for pat, repl in self.FORMULA_PATTERNS:
                result = re.sub(pat, repl, result)

        # Clean whitespace
        for pattern in self.WHITESPACE_PATTERNS:
            if len(pattern) == 2:
                pat, repl = pattern
                flags = 0
            elif len(pattern) == 3:
                pat, repl, flags = pattern
            else:
                continue
            result = re.sub(pat, repl, result, flags=flags)

        return result.strip()

    def extract_main_content(self, text: str) -> str:
        """
        Extract main content, removing headers and references

        Args:
            text: Full article text

        Returns:
            Main body text
        """
        # Try to find abstract start
        abstract_match = re.search(r'(?:Аннотация|Abstract)[\.:\s]*', text, re.IGNORECASE)

        # Try to find introduction/main body start
        intro_match = re.search(r'\n\s*(?:\d+\.\s*)?(?:Введение|Introduction|Постановка задачи)\s*\n',
                                text, re.IGNORECASE)

        # Try to find references section
        refs_match = re.search(r'\n\s*(?:Литература|Список\s+литературы|References)\s*\n',
                              text, re.IGNORECASE)

        start_pos = 0
        end_pos = len(text)

        # Start from abstract if found
        if abstract_match:
            start_pos = abstract_match.end()
        elif intro_match:
            start_pos = intro_match.start()

        # End at references if found
        if refs_match:
            end_pos = refs_match.start()

        return text[start_pos:end_pos]


class DatabaseProcessor:
    """Process articles from SQLite database"""

    def __init__(self, db_path: str, output_dir: str, config: Optional[ExtractionConfig] = None):
        """
        Initialize processor

        Args:
            db_path: Path to SQLite database
            output_dir: Directory for output JSON files
            config: Extraction configuration
        """
        self.db_path = Path(db_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.config = config or ExtractionConfig()
        self.extractor = KeywordExtractionService(self.config)
        self.cleaner = TextCleaner()

        # Statistics
        self.stats = {
            "total": 0,
            "processed": 0,
            "failed": 0,
            "skipped": 0,
            "errors": []
        }

    def get_articles(self, limit: Optional[int] = None,
                     offset: int = 0) -> List[Tuple[int, str, str, str, str]]:
        """
        Get articles from database

        Args:
            limit: Maximum number of articles
            offset: Offset for pagination

        Returns:
            List of (id, slug, title, abstract, full_text) tuples
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        query = """
            SELECT id, slug, title, abstract, full_text
            FROM articles
            WHERE has_full_text = 1 AND full_text IS NOT NULL AND full_text != ''
            ORDER BY id
        """

        if limit:
            query += f" LIMIT {limit}"
        if offset:
            query += f" OFFSET {offset}"

        cursor.execute(query)
        articles = cursor.fetchall()
        conn.close()

        return articles

    def process_article(self, article_id: int, slug: str, title: str,
                       abstract: str, full_text: str) -> Optional[dict]:
        """
        Process single article

        Args:
            article_id: Article ID
            slug: Article slug (for filename)
            title: Article title
            abstract: Article abstract
            full_text: Full article text

        Returns:
            Extraction result dict or None if failed
        """
        try:
            # ====================
            #      Clean text
            # ====================
            cleaned_text = self.cleaner.clean(full_text)
            main_content = self.cleaner.extract_main_content(cleaned_text)

            # Skip if too short after cleaning
            if len(main_content) < 500:
                logger.warning(f"Article {article_id} ({slug}): Text too short after cleaning ({len(main_content)} chars)")
                self.stats["skipped"] += 1
                return None

            # Create Document object
            doc = Document(
                doc_id=slug,
                text=main_content,
                meta={
                    "article_id": article_id,
                    "title": title,
                    "abstract": abstract
                }
            )

            # Extract keywords
            extraction_output = self.extractor.extract(doc)

            # Convert to dict and add metadata
            result = extraction_output.model_dump()
            result["metadata"] = {
                "article_id": article_id,
                "slug": slug,
                "title": title,
                "abstract": abstract,
                "original_length": len(full_text),
                "cleaned_length": len(main_content)
            }

            return result

        except Exception as e:
            logger.error(f"Error processing article {article_id} ({slug}): {e}")
            self.stats["errors"].append({
                "article_id": article_id,
                "slug": slug,
                "error": str(e)
            })
            self.stats["failed"] += 1
            return None

    def save_result(self, result: dict, slug: str):
        """Save extraction result to JSON file"""
        output_path = self.output_dir / f"{slug}.json"

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

    def process_all(self, limit: Optional[int] = None, offset: int = 0,
                    skip_existing: bool = True):
        """
        Process all articles from database

        Args:
            limit: Maximum number of articles to process
            offset: Starting offset
            skip_existing: Skip articles that already have results
        """
        articles = self.get_articles(limit, offset)
        self.stats["total"] = len(articles)

        logger.info(f"Processing {len(articles)} articles from {self.db_path}")

        for i, (article_id, slug, title, abstract, full_text) in enumerate(articles):
            # Check if already processed
            output_path = self.output_dir / f"{slug}.json"
            if skip_existing and output_path.exists():
                logger.debug(f"Skipping {slug} - already processed")
                self.stats["skipped"] += 1
                continue

            logger.info(f"Processing [{i+1}/{len(articles)}] {slug}")

            result = self.process_article(article_id, slug, title, abstract, full_text)

            if result:
                self.save_result(result, slug)
                self.stats["processed"] += 1

        # Print statistics
        logger.info(f"\nProcessing complete!")
        logger.info(f"  Total articles: {self.stats['total']}")
        logger.info(f"  Processed: {self.stats['processed']}")
        logger.info(f"  Skipped: {self.stats['skipped']}")
        logger.info(f"  Failed: {self.stats['failed']}")

        if self.stats["errors"]:
            logger.warning(f"  Errors: {len(self.stats['errors'])}")
            for err in self.stats["errors"][:5]:
                logger.warning(f"    - {err['slug']}: {err['error']}")


def main():
    parser = argparse.ArgumentParser(
        description="Process articles from SQLite database for keyword extraction"
    )

    parser.add_argument(
        "--db",
        type=str,
        default="../Parser/cyberleninka.db",
        help="Path to SQLite database"
    )

    parser.add_argument(
        "-o", "--output",
        type=str,
        default="./results",
        help="Output directory for JSON results"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of articles to process"
    )

    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Starting offset (for batch processing)"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=30,
        help="Number of keywords to extract per article"
    )

    parser.add_argument(
        "--no-skip",
        action="store_true",
        help="Reprocess articles even if results exist"
    )

    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Verbose output"
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Check database exists
    if not Path(args.db).exists():
        logger.error(f"Database not found: {args.db}")
        return 1

    # Configure extraction
    config = ExtractionConfig(
        top_k=args.top_k,
        use_dependency_parsing=True,
        use_textrank=True,
        use_c_value=True,
        use_np_chunking=False,
        use_semantic_merging=True,  # Disable for batch processing (faster)
        corpus_stats_path='./models/corpus_stats.json'  # Set if you have corpus statistics
    )

    # Process
    processor = DatabaseProcessor(args.db, args.output, config)
    processor.process_all(
        limit=args.limit,
        offset=args.offset,
        skip_existing=not args.no_skip
    )

    return 0


if __name__ == "__main__":
    exit(main())
