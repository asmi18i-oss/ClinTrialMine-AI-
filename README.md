# ClinTrialMine AI (v1.0.0)

**Automated Clinical Trial Discovery, Publication Truth-Gap Verification, and AI Evidence Synthesis Engine**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38%2B-FF4B4B.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](https://opensource.org/licenses/Apache-2.0)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0006--6385--8700-A6CE39.svg)](https://orcid.org/0009-0006-6385-8700)

## Overview
**ClinTrialMine AI** is an open-source research software platform designed to accelerate systematic clinical literature review and trial intelligence. It integrates live data from the **ClinicalTrials.gov REST API v2** and **Europe PMC / PubMed** with **Google Gemini AI** to extract structured evidence, detect unpublished completed trials (publication bias radar), analyze terminated study patterns, and evaluate candidate eligibility criteria.

## Key Capabilities
- **Live Clinical Registry Mining:** Real-time querying across disease conditions, drug interventions, clinical phases, recruitment statuses, and global/Indian hospital centers.
- **In-App Protocol Reader:** Inspect full study summaries, primary outcome measures, and inclusion/exclusion criteria inside a unified interface.
- **Publication Truth-Gap Radar:** Cross-references completed `NCT` identifiers against Europe PMC / PubMed to verify peer-reviewed publication availability.
- **Terminated Trial Autopsy:** Identifies early-stopped studies and synthesizes failure patterns.
- **Candidate Eligibility Matcher:** Evaluates age, biological sex, and clinical profiles against active recruiting trial protocols.
- **Research-Ready Exports:** One-click export of structured datasets (`.csv`) and bibliographic citations (`.bib`).

## Deployment & Configuration
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
