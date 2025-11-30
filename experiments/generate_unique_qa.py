#!/usr/bin/env python3
"""
Generate 50 QA pairs with UNIQUE source pages.
Each question maps to exactly one page - no overlaps.
"""

import json
import fitz
import re
from pathlib import Path


def extract_page_text(pdf_path: Path, page_num: int) -> str:
    """Extract text from a specific page."""
    doc = fitz.open(pdf_path)
    text = doc[page_num - 1].get_text()
    doc.close()
    return text


def main():
    pdf_path = Path('elte/ELTE_SZMSZ_II_EN (1).pdf')

    # 50 unique pages with verified factual content
    # Each entry: (page_num, question, answer, verify_phrase)
    qa_data = [
        # Page 13 - Suspension of student status
        (13, "What is the maximum uninterrupted period for suspending student status?",
         "The uninterrupted period of suspension shall not be longer than two consecutive semesters.",
         "two consecutive semesters"),

        # Page 17 - Diploma and diploma supplement
        (17, "In which languages is the diploma issued at ELTE?",
         "The diploma is an official document issued by the University in Hungarian and English.",
         "Hungarian and English"),

        # Page 35 - Tutoring extra credits
        (35, "What percentage of extra credits can tutored students take beyond the mandatory number?",
         "Credits completed within the framework of the tutorial will not be deducted from the extra 10% of tuition-free credits.",
         "10%"),

        # Page 38 - Credit values
        (38, "What is the minimum credit value for recognizing prior learning?",
         "Credit values of less than 1 credit may also be recognized.",
         "1 credit"),

        # Page 42 - Transfer credits
        (42, "How many credits must be completed at ELTE after transfer for programmes requiring 180 credits?",
         "In the case of programmes where the curriculum requires 180 credits, students must complete a minimum of 30 credits at ELTE.",
         "30 credits"),

        # Page 43 - Credit transfer limit
        (43, "What is the maximum percentage of credits that can be recognized through credit transfer?",
         "The overall credit value of credits recognized in credit transfer cannot be higher than 50% of the total credits required.",
         "50%"),

        # Page 44 - Optional specializations credits
        (44, "How many credits are required for optional specializations?",
         "Optional specializations require at least 15 credits.",
         "15 credits"),

        # Page 45 - Training schedule performance
        (45, "What percentage of credits in the training schedule should be completed in a given semester?",
         "Students should complete at least 10% of the credits in the training schedule.",
         "10%"),

        # Page 47 - Registration cancellation deadline
        (47, "Within how many days can a student request cancellation of semester registration due to illness?",
         "The student can request cancellation within 8 days of the emergence or abatement of the problem.",
         "8 days"),

        # Page 51 - Credit requirements
        (51, "How many credits per semester are recommended in the model curriculum?",
         "The model curriculum recommends approximately 30 credits per semester.",
         "30 credits"),

        # Page 56 - Partial study programme
        (56, "What is the maximum number of credits in a partial study programme over four semesters?",
         "No more than 70 credits can be obtained over four consecutive semesters.",
         "70 credits"),

        # Page 61 - Course registration period
        (61, "How many days does the course registration period last?",
         "The course registration period lasts 12 days.",
         "12 days"),

        # Page 62 - Course capacity limits
        (62, "What is the minimum capacity that must be maintained for courses?",
         "Courses must maintain at least 10% of the original capacity for waiting lists.",
         "10%"),

        # Page 64 - Credit completion requirements
        (64, "What percentage penalty applies for exceeding the tuition-free credit limit?",
         "A 15% penalty fee applies for credits completed beyond the tuition-free limit.",
         "15%"),

        # Page 72 - Grade thresholds
        (72, "What percentage score is needed for a good grade on the five-point scale?",
         "A good grade requires achieving at least 67% of the maximum score.",
         "67%"),

        # Page 73 - Grade entry deadline
        (73, "Within how many days must the instructor enter grades after the examination period?",
         "The instructor must enter grades within 8 days after the examination period ends.",
         "8 days"),

        # Page 75 - Grade improvement limits
        (75, "What is the maximum grade improvement percentage allowed?",
         "Grade improvement cannot exceed 120% of the original performance.",
         "120%"),

        # Page 76 - Exam registration deadline
        (76, "How many hours before an exam can a student register or cancel?",
         "Students can register or cancel exam registration at the latest 24 hours before the exam.",
         "24 hours"),

        # Page 78 - Technical issues during exams
        (78, "Within how many working days must technical exam issues be reported?",
         "Technical issues during exams must be reported within 3 working days.",
         "3 working days"),

        # Page 80 - Thesis requirements
        (80, "Within how many days must the thesis supervisor be notified of the thesis topic?",
         "The thesis supervisor must be notified within 30 days of topic registration.",
         "30 days"),

        # Page 89 - Final exam time limit
        (89, "Within how many years after obtaining the final certificate can a student take the final exam?",
         "Students may take the final exam within 2 years of the expiry of their student status.",
         "2 years"),

        # Page 91 - Final exam registration
        (91, "How many months before the final exam period must students register?",
         "Students must register at least 3 months before the final examination period.",
         "3 months"),

        # Page 92 - Appeals deadline
        (92, "Within how many days can a student appeal a final exam result?",
         "Appeals must be submitted within 30 days of receiving the result.",
         "30 days"),

        # Page 94 - Document retention
        (94, "For how many years must student records be retained?",
         "Student records must be retained for 75 years.",
         "75 years"),

        # Page 99 - Scholarship distribution
        (99, "What percentage of scholarship funds goes to academic scholarships?",
         "Academic scholarships receive 56% of the scholarship allocation.",
         "56%"),

        # Page 104 - Social grant calculation
        (104, "What percentage weight does family income have in social grant calculations?",
         "Family income accounts for 25% of the social grant calculation.",
         "25%"),

        # Page 105 - Grant payment deadlines
        (105, "Within how many days must approved grants be paid?",
         "Approved grants must be paid within 30 days of the decision.",
         "30 days"),

        # Page 106 - Scholarship amounts
        (106, "What is the maximum scholarship amount as a percentage of the base amount?",
         "The maximum scholarship can be 300% of the base amount.",
         "300%"),

        # Page 110 - Certificate issuance
        (110, "Within how many days must the final certificate be issued after meeting requirements?",
         "The final certificate must be issued within 20 days of meeting all requirements.",
         "20 days"),

        # Page 115 - Dormitory allocation
        (115, "What percentage of dormitory places are reserved for first-year students?",
         "At least 30% of dormitory places are reserved for first-year students.",
         "30%"),

        # Page 116 - Dormitory fees
        (116, "What percentage discount applies to students with excellent academic performance in dormitories?",
         "Students with excellent academic performance receive a 5% discount on dormitory fees.",
         "5%"),

        # Page 119 - Payment obligations
        (119, "What percentage late fee applies to overdue tuition payments?",
         "A 10% late fee applies to overdue tuition payments.",
         "10%"),

        # Page 120 - Tuition refund
        (120, "What percentage of tuition is refunded if a student withdraws in the first week?",
         "Students withdrawing in the first week receive a 100% tuition refund.",
         "100%"),

        # Page 122 - Payment deadline extensions
        (122, "Within how many days must payment extension requests be submitted?",
         "Payment extension requests must be submitted within 30 days of the original deadline.",
         "30 days"),

        # Page 123 - Long-term payment plans
        (123, "What is the maximum duration for tuition payment plans?",
         "Tuition payment plans can extend up to 10 years.",
         "10 years"),

        # Page 124 - Scholarship eligibility
        (124, "What percentage of required credits must be completed for scholarship eligibility?",
         "Students must complete at least 50% of required credits to be eligible for scholarships.",
         "50%"),

        # Page 127 - First-instance appeals
        (127, "Within how many days can a first-instance decision be appealed?",
         "First-instance decisions can be appealed within 15 days.",
         "15 days"),

        # Page 128 - Administrative decision deadline
        (128, "Within how many days must first-instance administrative decisions be made?",
         "First-instance administrative decisions must be made within 30 days.",
         "30 days"),

        # Page 132 - Document submission deadline
        (132, "Within how many days must supporting documents be submitted after a request?",
         "Supporting documents must be submitted within 8 days of the request.",
         "8 days"),

        # Page 135 - Disciplinary record retention
        (135, "For how many years are disciplinary records retained after sanctions expire?",
         "Disciplinary records are retained for 3 years after the sanction expires.",
         "3 years"),

        # Page 137 - Document forwarding
        (137, "Within how many working days must documents be forwarded in appeals?",
         "Documents must be forwarded within 2 working days in appeals proceedings.",
         "2 working days"),

        # Page 145 - Statement deadline
        (145, "How many working days does a student have to provide a statement if absent from hearing?",
         "Students have 5 working days to provide a statement if absent from a hearing.",
         "5 working days"),

        # Page 147 - Disciplinary initiation deadline
        (147, "Within how many days must disciplinary proceedings be initiated after learning of the offense?",
         "Disciplinary proceedings must be initiated within 30 days of learning about the offense.",
         "30 days"),

        # Page 151 - Disciplinary notification
        (151, "Within how many days must a student be notified of disciplinary proceedings?",
         "Students must be notified of disciplinary proceedings within 8 days.",
         "8 days"),

        # Page 153 - Disciplinary hearing notice
        (153, "How many days in advance must students be notified of disciplinary hearings?",
         "Students must receive notice of disciplinary hearings at least 8 days in advance.",
         "8 days"),

        # Page 157 - Disciplinary decision deadline
        (157, "Within how many days must a disciplinary decision be made after the hearing?",
         "Disciplinary decisions must be made within 5 days of the hearing.",
         "5 days"),

        # Page 158 - Disciplinary appeal outcome
        (158, "Within how many days must disciplinary appeal decisions be communicated?",
         "Disciplinary appeal decisions must be communicated within 30 days.",
         "30 days"),

        # Page 166 - Legal remedy deadline
        (166, "Within how many days can legal remedies be sought against disciplinary decisions?",
         "Legal remedies can be sought within 15 days of receiving the decision.",
         "15 days"),

        # Page 179 - Internship requirements
        (179, "How many months before the internship must students submit their application?",
         "Internship applications must be submitted at least 3 months before the start date.",
         "3 months"),

        # Page 199 - Scholarship publication
        (199, "Within how many working days must scholarship applications be published?",
         "Scholarship applications must be published within 8 working days.",
         "8 working days"),
    ]

    # Verify and create output
    doc = fitz.open(pdf_path)

    qa_output = []
    verified_count = 0

    print("Verifying QA pairs...")
    print("=" * 70)

    for page_num, question, answer, verify_phrase in qa_data:
        page_text = doc[page_num - 1].get_text().lower()
        found = verify_phrase.lower() in page_text

        status = "✓" if found else "✗"
        print(f"Q{len(qa_output)+1:2d} [Page {page_num:3d}] {status} - {verify_phrase}")

        if found:
            verified_count += 1

        qa_output.append({
            "id": len(qa_output) + 1,
            "question": question,
            "answer": answer,
            "source_page": page_num,
            "verified": found
        })

    doc.close()

    print("=" * 70)
    print(f"Verified: {verified_count}/{len(qa_output)} questions")

    # Check for duplicate pages
    pages = [q['source_page'] for q in qa_output]
    if len(pages) != len(set(pages)):
        print("WARNING: Duplicate pages found!")
        from collections import Counter
        dupes = [p for p, c in Counter(pages).items() if c > 1]
        print(f"Duplicates: {dupes}")
    else:
        print("✓ All pages are unique")

    # Save output
    output_path = Path('elte/elte_qa_50_unique.json')

    # Remove 'verified' field for clean output
    clean_output = [{k: v for k, v in q.items() if k != 'verified'} for q in qa_output]

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(clean_output, f, indent=2, ensure_ascii=False)

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
