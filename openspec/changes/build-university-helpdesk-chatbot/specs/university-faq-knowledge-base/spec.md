# Spec Delta

## Purpose

Maintains a curated university help-desk FAQ knowledge base and provides fast, offline lexical retrieval to ground assistant answers in accurate campus policies across five core student domains.

## ADDED Requirements

### Requirement: Comprehensive five-domain university FAQ corpus
The system MUST ship a structured JSON FAQ knowledge base containing at least 25 university help-desk entries balanced across `admissions`, `fee_deadlines`, `timetables`, `labs`, and `events`, with each entry containing an identifier, category, question, answer, and keywords list.

#### Scenario: All five campus domains are represented
- **WHEN** the FAQ knowledge base is loaded from `data/university_faq.json`
- **THEN** the corpus contains entries for all five categories (`admissions`, `fee_deadlines`, `timetables`, `labs`, `events`) and at least 25 total valid FAQ records

#### Scenario: Relative FAQ path resolution
- **WHEN** the knowledge base is initialized with the default relative path from either the project root or a subdirectory
- **THEN** it resolves and loads `data/university_faq.json` without failing due to working-directory differences

### Requirement: Lightweight offline FAQ search
The system SHALL rank FAQ entries against a student's query using offline token and keyword relevance scoring, returning up to `top_k` matches ordered by descending score and excluding zero-score entries.

#### Scenario: Relevant university query returns ranked FAQs
- **WHEN** a student searches for a campus topic such as tuition late fees or lab booking hours
- **THEN** the search returns up to `top_k` matching FAQ records with positive relevance scores sorted from highest to lowest

#### Scenario: Unrelated query returns no matches
- **WHEN** a query shares no meaningful tokens or keywords with any FAQ entry
- **THEN** the search returns an empty result list rather than irrelevant fallback entries

### Requirement: Prompt-ready reference context formatting
The system SHALL format retrieved FAQ matches into a clean, readable reference block suitable for inclusion in a system prompt, and return an empty string when no FAQ matches exist.

#### Scenario: Formatting non-empty search results
- **WHEN** a query matches one or more FAQ entries
- **THEN** the formatted context contains each matched entry's category, question, and authoritative answer in structured text

#### Scenario: Formatting when no entries match
- **WHEN** a query produces zero FAQ matches
- **THEN** the context formatter returns an empty string
