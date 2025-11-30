#!/usr/bin/env python3
"""
Extract QA pairs from PDF by finding specific factual content.
Searches for numbers, dates, percentages - things that are unambiguous.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Tuple
import fitz  # PyMuPDF


def extract_pages(pdf_path: Path) -> Dict[int, str]:
    """Extract text from PDF pages."""
    doc = fitz.open(pdf_path)
    pages = {}
    for i in range(len(doc)):
        pages[i + 1] = doc[i].get_text()
    doc.close()
    return pages


def find_factual_content(pages: Dict[int, str]) -> List[Dict]:
    """
    Find specific factual content (numbers, dates, percentages) that can form
    unambiguous questions with single-page answers.
    """
    qa_pairs = []
    qa_id = 1

    # Patterns to search for
    patterns = [
        # Credits
        (r'(\d+)\s*credits?', 'credits'),
        # Days/time limits
        (r'within\s+(\d+)\s+days?', 'days'),
        (r'(\d+)\s+days?', 'days'),
        # Percentages
        (r'(\d+(?:\.\d+)?)\s*%', 'percent'),
        # Semesters
        (r'(\d+|two|three|four)\s+consecutive\s+semesters?', 'semesters'),
        # Years
        (r'within\s+(\d+)\s+years?', 'years'),
        # Dates
        (r'by\s+(\d+\s+(?:January|February|March|April|May|June|July|August|September|October|November|December))', 'date'),
        (r'(\d+\s+(?:January|February|March|April|May|June|July|August|September|October|November|December))', 'date'),
        # Hours
        (r'(\d+)\s+hours?', 'hours'),
        # Working days
        (r'(\d+)\s+working\s+days?', 'working_days'),
    ]

    found_facts = []

    for page_num, text in pages.items():
        # Clean text
        text_clean = re.sub(r'\s+', ' ', text)

        for pattern, fact_type in patterns:
            matches = re.finditer(pattern, text_clean, re.IGNORECASE)
            for match in matches:
                # Get context (100 chars before and after)
                start = max(0, match.start() - 100)
                end = min(len(text_clean), match.end() + 100)
                context = text_clean[start:end]

                found_facts.append({
                    'page': page_num,
                    'value': match.group(0),
                    'type': fact_type,
                    'context': context
                })

    return found_facts


def main():
    pdf_path = Path('elte/ELTE_SZMSZ_II_EN (1).pdf')
    print(f"Reading: {pdf_path}")

    pages = extract_pages(pdf_path)
    print(f"Extracted {len(pages)} pages\n")

    # Find facts
    facts = find_factual_content(pages)

    # Group by type and show samples
    by_type = {}
    for fact in facts:
        t = fact['type']
        if t not in by_type:
            by_type[t] = []
        by_type[t].append(fact)

    print("Found factual content:")
    print("=" * 60)
    for fact_type, items in sorted(by_type.items()):
        print(f"\n{fact_type.upper()} ({len(items)} found):")
        # Show first 5 unique values
        seen = set()
        for item in items[:20]:
            key = (item['page'], item['value'])
            if key not in seen:
                seen.add(key)
                print(f"  Page {item['page']:3d}: {item['value']}")
                if len(seen) >= 5:
                    break


if __name__ == "__main__":
    main()
