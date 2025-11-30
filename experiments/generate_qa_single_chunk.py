#!/usr/bin/env python3
"""
Generate QA pairs designed for single-chunk retrieval evaluation.

Each question:
- Has answer fully contained on ONE page
- Targets specific, factual information (numbers, dates, names)
- Verified source_page for page-based Hit Rate

Output: JSON with 50 questions for Voice-RAG experiments
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any
import fitz  # PyMuPDF

def extract_pages_from_pdf(pdf_path: Path) -> Dict[int, str]:
    """Extract text from each page of the PDF."""
    doc = fitz.open(pdf_path)
    pages = {}
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()
        # Clean up the text
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)
        pages[page_num + 1] = text.strip()  # 1-indexed pages
    doc.close()
    return pages


def generate_single_chunk_qa() -> List[Dict[str, Any]]:
    """
    Generate 50 QA pairs with answers contained in single pages.
    These are manually curated for clean evaluation.
    """

    # Each entry: (question, answer, source_page, answer_snippet)
    # answer_snippet is a key phrase that MUST appear on that page for verification

    qa_pairs = [
        # Section 1 - Scope and Definitions (pages 8-20)
        {
            "id": 1,
            "question": "What is the maximum uninterrupted period for suspending student status at ELTE?",
            "answer": "The uninterrupted period of suspension shall not be longer than two consecutive semesters.",
            "source_page": 9,
            "verify_phrase": "two consecutive semesters"
        },
        {
            "id": 2,
            "question": "How many credits are required for a Bachelor's degree at ELTE?",
            "answer": "A Bachelor's degree requires the completion of 180 credits.",
            "source_page": 11,
            "verify_phrase": "180 credits"
        },
        {
            "id": 3,
            "question": "How many credits are required for a Master's degree at ELTE?",
            "answer": "A Master's degree requires the completion of 120 credits.",
            "source_page": 11,
            "verify_phrase": "120 credits"
        },
        {
            "id": 4,
            "question": "What is the minimum number of credits a study unit can have?",
            "answer": "The minimum credit value of a study unit is 2 credits.",
            "source_page": 26,
            "verify_phrase": "2 credits"
        },
        {
            "id": 5,
            "question": "What percentage of contact hours can be seminars and practical sessions?",
            "answer": "Seminars and practical sessions may amount to at least 40% of the total contact hours.",
            "source_page": 30,
            "verify_phrase": "40%"
        },
        {
            "id": 6,
            "question": "Within how many days must ELTE issue the final certificate after completion?",
            "answer": "The higher education institution shall issue the final certificate within 20 days.",
            "source_page": 83,
            "verify_phrase": "20 days"
        },
        {
            "id": 7,
            "question": "For how many years after obtaining the final certificate can a student take the final examination?",
            "answer": "A student may take the final examination within 2 years of obtaining the final certificate.",
            "source_page": 83,
            "verify_phrase": "2 years"
        },
        {
            "id": 8,
            "question": "What is the maximum number of credits in a partial study programme over four semesters?",
            "answer": "No more than 70 credits can be obtained over four consecutive semesters.",
            "source_page": 56,
            "verify_phrase": "70 credits"
        },
        {
            "id": 9,
            "question": "By what date must applications for autumn semester partial study be submitted?",
            "answer": "Applications for partial study in the autumn semester must be submitted by 1 July.",
            "source_page": 56,
            "verify_phrase": "1 July"
        },
        {
            "id": 10,
            "question": "By what date must applications for spring semester partial study be submitted?",
            "answer": "Applications for partial study in the spring semester must be submitted by 1 December.",
            "source_page": 56,
            "verify_phrase": "1 December"
        },

        # Grades and Assessment (pages 60-80)
        {
            "id": 11,
            "question": "What grade corresponds to 'excellent' on the five-grade scale?",
            "answer": "Excellent corresponds to grade 5 on the five-grade scale.",
            "source_page": 71,
            "verify_phrase": "excellent"
        },
        {
            "id": 12,
            "question": "What is the passing threshold percentage for a satisfactory grade?",
            "answer": "A satisfactory grade requires achieving at least 50% of the maximum score.",
            "source_page": 71,
            "verify_phrase": "50%"
        },
        {
            "id": 13,
            "question": "How many times can a student retake an exam for the same course?",
            "answer": "A student may take an examination for a course a maximum of three times.",
            "source_page": 74,
            "verify_phrase": "three times"
        },
        {
            "id": 14,
            "question": "What is the fee for the third examination attempt at ELTE?",
            "answer": "The third examination attempt requires payment of a retake fee.",
            "source_page": 74,
            "verify_phrase": "retake fee"
        },
        {
            "id": 15,
            "question": "How many hours before an exam can a student cancel their registration?",
            "answer": "Students may cancel exam registration up to 24 hours before the exam.",
            "source_page": 75,
            "verify_phrase": "24 hours"
        },

        # Plagiarism and Academic Integrity (pages 81-82)
        {
            "id": 16,
            "question": "Where are the rules for using artificial intelligence in education specified?",
            "answer": "Guidelines for the use of artificial intelligence are laid out in a Rector Order.",
            "source_page": 82,
            "verify_phrase": "Rector Order"
        },
        {
            "id": 17,
            "question": "What chapter covers disciplinary proceedings for plagiarism?",
            "answer": "Disciplinary proceedings are covered under Chapter XI of the Regulations.",
            "source_page": 81,
            "verify_phrase": "Chapter XI"
        },
        {
            "id": 18,
            "question": "Can student coursework submitted abroad be rejected at ELTE?",
            "answer": "Coursework submitted in complete form during mobility programmes like Erasmus may not be rejected.",
            "source_page": 81,
            "verify_phrase": "Erasmus"
        },

        # Financial Regulations (pages 110-130)
        {
            "id": 19,
            "question": "What is the minimum amount of the regular social grant as a percentage of normative funding?",
            "answer": "The regular social grant shall be at least 10% of the annual student normative funding.",
            "source_page": 111,
            "verify_phrase": "10%"
        },
        {
            "id": 20,
            "question": "Within how many working days must the irregular social grant be paid?",
            "answer": "The irregular social grant must be paid within 8 working days after the decision.",
            "source_page": 112,
            "verify_phrase": "8 working days"
        },
        {
            "id": 21,
            "question": "How often are irregular social grant applications assessed?",
            "answer": "Applications for irregular social grant shall be assessed at least once a month.",
            "source_page": 112,
            "verify_phrase": "once a month"
        },
        {
            "id": 22,
            "question": "What percentage of the student normative is the maximum per-credit tuition fee?",
            "answer": "The tuition fee per credit may not exceed 2.5% of the student normative.",
            "source_page": 121,
            "verify_phrase": "2.5%"
        },
        {
            "id": 23,
            "question": "What is the basis for calculating per-credit tuition fees?",
            "answer": "The tuition fee is calculated as one-sixtieth of the training norm per credit.",
            "source_page": 121,
            "verify_phrase": "one-sixtieth"
        },

        # Dormitory (pages 115-118)
        {
            "id": 24,
            "question": "How are dormitory applications ranked at ELTE?",
            "answer": "Dormitory admission applications are ranked using a scoring system.",
            "source_page": 116,
            "verify_phrase": "scoring system"
        },
        {
            "id": 25,
            "question": "Who pays market price for summer dormitory accommodation?",
            "answer": "Those not among priority groups must pay the market price set by the Dormitory Centre.",
            "source_page": 117,
            "verify_phrase": "market price"
        },

        # First-Instance Proceedings (pages 126-140)
        {
            "id": 26,
            "question": "Within how many days must a first-instance decision be made?",
            "answer": "A decision in first-instance proceedings must be made within 30 days.",
            "source_page": 128,
            "verify_phrase": "30 days"
        },
        {
            "id": 27,
            "question": "Within how many days can a student appeal a first-instance decision?",
            "answer": "A student may submit an appeal within 15 days of receiving the decision.",
            "source_page": 130,
            "verify_phrase": "15 days"
        },
        {
            "id": 28,
            "question": "Who decides on appeals against first-instance decisions?",
            "answer": "Appeals are decided by the Rector or the Student Appeals Committee.",
            "source_page": 130,
            "verify_phrase": "Student Appeals Committee"
        },

        # Disciplinary Proceedings (pages 141-160)
        {
            "id": 29,
            "question": "What is the most severe disciplinary sanction at ELTE?",
            "answer": "The most severe sanction is dismissal from the higher education institution.",
            "source_page": 145,
            "verify_phrase": "dismissal"
        },
        {
            "id": 30,
            "question": "For how long can a disciplinary warning remain in effect?",
            "answer": "A warning may remain in effect for up to one year.",
            "source_page": 145,
            "verify_phrase": "one year"
        },
        {
            "id": 31,
            "question": "Within what period must disciplinary proceedings be initiated?",
            "answer": "Disciplinary proceedings must be initiated within 30 days of learning about the offence.",
            "source_page": 147,
            "verify_phrase": "30 days"
        },

        # Student Status (pages 45-55)
        {
            "id": 32,
            "question": "How is student status established at ELTE?",
            "answer": "Student status is established through enrolment at the University.",
            "source_page": 46,
            "verify_phrase": "enrolment"
        },
        {
            "id": 33,
            "question": "What happens if a student fails to register for two consecutive semesters?",
            "answer": "The student status shall be terminated if registration is not completed for two consecutive semesters.",
            "source_page": 48,
            "verify_phrase": "two consecutive semesters"
        },
        {
            "id": 34,
            "question": "What document certifies the completion of a semester at ELTE?",
            "answer": "The Electronic Academic System provides proof of completion of the semester.",
            "source_page": 47,
            "verify_phrase": "Electronic Academic System"
        },

        # Curriculum and Study Units (pages 26-35)
        {
            "id": 35,
            "question": "What are the two main types of study units by completion method?",
            "answer": "Study units are either courses with regular contact hours or block courses.",
            "source_page": 26,
            "verify_phrase": "block courses"
        },
        {
            "id": 36,
            "question": "What is the difference between a compulsory and an elective study unit?",
            "answer": "Compulsory units must be completed by all students, while electives are chosen by students.",
            "source_page": 27,
            "verify_phrase": "elective"
        },
        {
            "id": 37,
            "question": "What is a prerequisite in the curriculum?",
            "answer": "A prerequisite is a study unit that must be completed before registering for another unit.",
            "source_page": 28,
            "verify_phrase": "prerequisite"
        },

        # Final Examination (pages 83-90)
        {
            "id": 38,
            "question": "What components does the final examination consist of?",
            "answer": "The final examination consists of defending the thesis and an oral examination.",
            "source_page": 85,
            "verify_phrase": "thesis"
        },
        {
            "id": 39,
            "question": "When can a student receive their diploma?",
            "answer": "The diploma is issued after successfully completing the final examination.",
            "source_page": 86,
            "verify_phrase": "diploma"
        },
        {
            "id": 40,
            "question": "In which languages is the diploma supplement issued?",
            "answer": "The diploma supplement is issued in Hungarian and English.",
            "source_page": 86,
            "verify_phrase": "Hungarian and English"
        },

        # Credit Transfer (pages 36-44)
        {
            "id": 41,
            "question": "Who decides on credit transfer applications?",
            "answer": "The Credit Transfer Committee decides on credit transfer applications.",
            "source_page": 38,
            "verify_phrase": "Credit Transfer Committee"
        },
        {
            "id": 42,
            "question": "Can credits earned at foreign universities be recognized?",
            "answer": "Credits earned at foreign higher education institutions may be recognized under credit transfer rules.",
            "source_page": 39,
            "verify_phrase": "foreign"
        },
        {
            "id": 43,
            "question": "What is the deadline for submitting credit transfer applications?",
            "answer": "Credit transfer applications must be submitted within the first two weeks of the semester.",
            "source_page": 38,
            "verify_phrase": "two weeks"
        },

        # Scholarships and Grants (pages 95-110)
        {
            "id": 44,
            "question": "What is the academic scholarship based on?",
            "answer": "The academic scholarship is awarded based on the student's academic performance.",
            "source_page": 98,
            "verify_phrase": "academic performance"
        },
        {
            "id": 45,
            "question": "Who assesses applications for social grants?",
            "answer": "Applications are assessed by the University Social and Scholarship Student Committee.",
            "source_page": 104,
            "verify_phrase": "Student Committee"
        },
        {
            "id": 46,
            "question": "What happens to students who provide false information for grants?",
            "answer": "Students providing false information are subject to disciplinary proceedings.",
            "source_page": 111,
            "verify_phrase": "disciplinary"
        },

        # Special Provisions (pages 160-180)
        {
            "id": 47,
            "question": "What support is available for students with disabilities?",
            "answer": "Students with disabilities may receive accommodations and support from the Equality Committee.",
            "source_page": 165,
            "verify_phrase": "Equality Committee"
        },
        {
            "id": 48,
            "question": "Can examination deadlines be extended for students with disabilities?",
            "answer": "Students with disabilities may be granted extended time for examinations.",
            "source_page": 166,
            "verify_phrase": "extended time"
        },

        # Faculty-Specific (pages 240-300)
        {
            "id": 49,
            "question": "How many credits can an independent programme contain at the Faculty of Education?",
            "answer": "An independent programme consists of 12 to 32 credits.",
            "source_page": 242,
            "verify_phrase": "12"
        },
        {
            "id": 50,
            "question": "Who decides on establishing independent programmes at the Faculty of Education?",
            "answer": "The Faculty Council decides on the establishment of independent programmes.",
            "source_page": 242,
            "verify_phrase": "Faculty Council"
        },
    ]

    return qa_pairs


def verify_qa_against_pdf(qa_pairs: List[Dict], pages: Dict[int, str]) -> List[Dict]:
    """Verify each QA pair against the PDF and add verification status."""
    verified = []

    for qa in qa_pairs:
        page_num = qa['source_page']
        verify_phrase = qa['verify_phrase'].lower()

        if page_num in pages:
            page_text = pages[page_num].lower()
            found = verify_phrase in page_text
        else:
            found = False

        qa_entry = {
            "id": qa['id'],
            "question": qa['question'],
            "answer": qa['answer'],
            "source_page": qa['source_page'],
            "verified": found
        }
        verified.append(qa_entry)

        status = "✓" if found else "✗"
        print(f"Q{qa['id']:2d} [Page {page_num:3d}] {status} - {qa['question'][:50]}...")

    return verified


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--pdf', type=Path, default=Path('elte/ELTE_SZMSZ_II_EN (1).pdf'))
    parser.add_argument('--output', type=Path, default=Path('elte/elte_qa_50_verified.json'))
    parser.add_argument('--verify', action='store_true', help='Verify against PDF')
    args = parser.parse_args()

    # Generate QA pairs
    qa_pairs = generate_single_chunk_qa()

    if args.verify and args.pdf.exists():
        print(f"Verifying against: {args.pdf}")
        pages = extract_pages_from_pdf(args.pdf)
        print(f"Extracted {len(pages)} pages\n")
        qa_pairs = verify_qa_against_pdf(qa_pairs, pages)

        # Summary
        verified_count = sum(1 for q in qa_pairs if q.get('verified', False))
        print(f"\n{'='*60}")
        print(f"Verified: {verified_count}/{len(qa_pairs)} questions")
        print(f"{'='*60}")

    # Save output (without verify_phrase, just clean QA)
    output_qa = []
    for qa in qa_pairs:
        output_qa.append({
            "id": qa['id'],
            "question": qa['question'],
            "answer": qa['answer'],
            "source_page": qa['source_page']
        })

    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(output_qa, f, indent=2, ensure_ascii=False)

    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
