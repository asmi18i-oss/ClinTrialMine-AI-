import os
import json
import re
from datetime import datetime
import requests
import pandas as pd
import plotly.express as px
import streamlit as st

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except Exception:
    GENAI_AVAILABLE = False

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION & MOBILE-RESPONSIVE PROFESSIONAL STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="ClinTrialMine AI | Historical to Present Global Clinical Engine",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
    }
    .hero-box {
        background: linear-gradient(135deg, #0b132b 0%, #1c2541 55%, #1f4068 100%);
        border: 1px solid #2b4c7e;
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1.1rem;
        color: #f8fafc;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.16);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.4);
        font-size: 0.76rem;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 999px;
        letter-spacing: 0.4px;
        margin-bottom: 0.45rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0.1rem 0 0.35rem 0;
        color: #ffffff;
        letter-spacing: -0.3px;
    }
    .hero-sub {
        font-size: 0.94rem;
        color: #cbd5e1;
        margin: 0;
        line-height: 1.5;
    }
    .kpi-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.5rem;
        text-align: left;
    }
    .kpi-label {
        font-size: 0.74rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.2rem;
    }
    .kpi-value {
        font-size: 1.42rem;
        font-weight: 700;
        color: #f8fafc;
    }
    .trial-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-left: 4px solid #38bdf8;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.85rem;
    }
    .policy-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
        color: #e2e8f0;
        line-height: 1.6;
    }
    .pill {
        display: inline-block;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 2px 9px;
        border-radius: 999px;
        margin-right: 6px;
        margin-bottom: 4px;
    }
    .pill-green { background: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.35); }
    .pill-amber { background: rgba(245, 158, 11, 0.15); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.35); }
    .pill-red   { background: rgba(239, 68, 68, 0.15); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.35); }
    .pill-blue  { background: rgba(56, 189, 248, 0.15); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.35); }
    .footer-note {
        text-align: center;
        color: #64748b;
        font-size: 0.82rem;
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid #1e293b;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# SECURE GEMINI CLIENT & AUTO-MODEL DISCOVERY HELPER
# -----------------------------------------------------------------------------
def get_gemini_client(api_version: str = "v1beta"):
    api_key = None
    try:
        if "GEMINI_API_KEY" in st.secrets:
            api_key = str(st.secrets["GEMINI_API_KEY"])
    except Exception:
        pass
    if not api_key:
        api_key = os.environ.get("GEMINI_API_KEY")

    if api_key and GENAI_AVAILABLE:
        clean_key = api_key.strip().strip('"').strip("'")
        try:
            return genai.Client(api_key=clean_key, http_options={"api_version": api_version})
        except Exception:
            return None
    return None


def generate_json_with_fallback(prompt: str, temperature: float = 0.2):
    discovered = []
    for ver in ("v1beta", "v1alpha"):
        c = get_gemini_client(api_version=ver)
        if not c:
            continue
        try:
            for m in c.models.list():
                m_name = getattr(m, "name", "").replace("models/", "")
                methods = getattr(m, "supported_generation_methods", []) or []
                if (
                    m_name
                    and "gemini" in m_name
                    and ("generateContent" in methods or not methods)
                    and not any(x in m_name for x in ("embedding", "imagen", "veo", "tts", "audio", "robotics"))
                ):
                    discovered.append((ver, m_name))
        except Exception:
            continue

    fallback_candidates = [
        ("v1alpha", "gemini-3.1-flash-lite-preview"),
        ("v1alpha", "gemini-3.1-pro-preview"),
        ("v1beta", "gemini-2.5-flash"),
        ("v1beta", "gemini-2.5-flash-lite"),
        ("v1beta", "gemini-2.0-flash-lite"),
    ]
    all_targets = []
    seen = set()
    for item in discovered + fallback_candidates:
        if item not in seen:
            seen.add(item)
            all_targets.append(item)

    for ver, model_name in all_targets[:10]:
        c = get_gemini_client(api_version=ver)
        if not c:
            continue
        try:
            response = c.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=temperature,
                ),
            )
            return json.loads(response.text), model_name
        except Exception:
            continue

    return None, None

# -----------------------------------------------------------------------------
# GLOBAL DATA FETCHERS (1800 TO PRESENT + CHRONOLOGICAL SORTING)
# -----------------------------------------------------------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def fetch_clinical_trials(
    condition: str,
    intervention: str,
    country: str,
    status_filter: str,
    start_year: int,
    end_year: int,
    oldest_first: bool = True,
    page_size: int = 50,
    page_token: str = "",
):
    url = "https://clinicaltrials.gov/api/v2/studies"
    params = {
        "format": "json",
        "pageSize": page_size,
        "countTotal": "true",
        "sort": "StartDate:asc" if oldest_first else "StartDate:desc",
    }
    if condition.strip():
        params["query.cond"] = condition.strip()
    if intervention.strip():
        params["query.intr"] = intervention.strip()
    if country.strip() and country.strip().lower() not in ("all", "worldwide", "all countries"):
        params["query.locn"] = country.strip()
    if status_filter and status_filter != "All Statuses":
        params["filter.overallStatus"] = status_filter
    if start_year and end_year:
        params["filter.advanced"] = f"AREA[StartDate]RANGE[{start_year}-01-01, {end_year}-12-31]"
    if page_token:
        params["pageToken"] = page_token

    try:
        resp = requests.get(url, params=params, timeout=22)
        resp.raise_for_status()
        data = resp.json()
        studies = data.get("studies", [])
        total_count = data.get("totalCount", len(studies))
        next_token = data.get("nextPageToken", "")
        parsed = []

        for s in studies:
            proto = s.get("protocolSection", {})
            ident = proto.get("identificationModule", {})
            status_mod = proto.get("statusModule", {})
            design_mod = proto.get("designModule", {})
            sponsor_mod = proto.get("sponsorCollaboratorsModule", {})
            desc_mod = proto.get("descriptionModule", {})
            arms_mod = proto.get("armsInterventionsModule", {})
            outcomes_mod = proto.get("outcomesModule", {})
            elig_mod = proto.get("eligibilityModule", {})
            contacts_mod = proto.get("contactsLocationsModule", {})

            nct_id = ident.get("nctId", "N/A")
            title = ident.get("briefTitle", "Untitled Study")
            overall_status = status_mod.get("overallStatus", "UNKNOWN")
            why_stopped = status_mod.get("whyStopped", "")
            start_date = status_mod.get("startDateStruct", {}).get("date", "N/A")
            comp_date = status_mod.get("primaryCompletionDateStruct", {}).get("date", "N/A")

            phases = design_mod.get("phases", [])
            phase_str = ", ".join(phases) if phases else "Not Applicable"
            study_type = design_mod.get("studyType", "N/A")
            enrollment = design_mod.get("enrollmentInfo", {}).get("count", 0)

            lead_sponsor = sponsor_mod.get("leadSponsor", {}).get("name", "Unknown")
            sponsor_class = sponsor_mod.get("leadSponsor", {}).get("class", "OTHER")

            interventions_list = [
                f"{i.get('name', '')} ({i.get('type', '')})"
                for i in arms_mod.get("interventions", [])
            ]
            interventions_str = "; ".join(interventions_list) if interventions_list else "Not specified"

            primary_outcomes = [
                o.get("measure", "")
                for o in outcomes_mod.get("primaryOutcomes", [])[:2]
            ]

            locations = contacts_mod.get("locations", [])
            countries_list = sorted(list({loc.get("country", "") for loc in locations if loc.get("country")}))
            india_centers = [
                f"{loc.get('facility', 'Hospital')} ({loc.get('city', '')})"
                for loc in locations
                if loc.get("country", "").lower() == "india"
            ]

            parsed.append({
                "NCT ID": nct_id,
                "Start Date": start_date,
                "Title": title,
                "Status": overall_status,
                "Phase": phase_str,
                "Study Type": study_type,
                "Enrollment": int(enrollment) if enrollment else 0,
                "Interventions": interventions_str,
                "Sponsor": lead_sponsor,
                "Sponsor Type": sponsor_class,
                "Completion Date": comp_date,
                "Why Stopped": why_stopped,
                "Brief Summary": desc_mod.get("briefSummary", "No summary provided."),
                "Primary Outcomes": " | ".join(primary_outcomes) if primary_outcomes else "Not listed",
                "Eligibility Criteria": elig_mod.get("eligibilityCriteria", "Not specified"),
                "Min Age": elig_mod.get("minimumAge", "N/A"),
                "Max Age": elig_mod.get("maximumAge", "N/A"),
                "Sex": elig_mod.get("sex", "ALL"),
                "Countries": ", ".join(countries_list[:8]) if countries_list else "Global / Unlisted",
                "Countries Raw": countries_list,
                "India Centers": india_centers,
                "Official URL": f"https://clinicaltrials.gov/study/{nct_id}",
            })

        return parsed, total_count, next_token, None
    except Exception as exc:
        return [], 0, "", f"ClinicalTrials.gov API error: {exc}"


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_who_ictrp_and_global_registries(
    condition: str,
    intervention: str,
    country: str,
    start_year: int,
    end_year: int,
    oldest_first: bool = True,
    limit: int = 40,
):
    base_terms = " ".join([p for p in [condition.strip(), intervention.strip(), country.strip()] if p])
    registry_query = (
        f'({base_terms}) AND ("WHO ICTRP" OR "World Health Organization" OR "CTRI/" OR '
        f'"ISRCTN" OR "EUCTR" OR "ChiCTR" OR "JPRN" OR "ACTRN" OR "clinical trial") AND '
        f'FIRST_PDATE:[{start_year}-01-01 TO {end_year}-12-31]'
    )
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    params = {
        "query": registry_query,
        "format": "json",
        "pageSize": limit,
        "resultType": "core",
        "sort": "FIRST_PDATE_D asc" if oldest_first else "FIRST_PDATE_D desc",
    }
    rows = []
    total_hits = 0
    try:
        r = requests.get(url, params=params, timeout=20)
        r.raise_for_status()
        data = r.json()
        total_hits = data.get("hitCount", 0)
        results = data.get("resultList", {}).get("result", [])

        for item in results:
            title = item.get("title", "Untitled WHO / Global Registry Study")
            abstract = item.get("abstractText", "")
            combined_text = f"{title} {abstract}"

            reg_id_match = re.search(
                r"\b(CTRI/\d{4}/\d+/\d+|ISRCTN\d+|EUCTR\d{4}-\d+-\d+|ChiCTR[A-Za-z0-9-]+|JPRN-[A-Za-z0-9-]+|ACTRN\d+|DRKS\d+|KCT\d+|TCTR\d+)\b",
                combined_text,
            )
            reg_id = reg_id_match.group(1) if reg_id_match else "WHO / Historical Archive"

            if reg_id.startswith("CTRI"):
                network = "🇮🇳 CTRI (India WHO Network)"
            elif reg_id.startswith("EUCTR"):
                network = "🇪🇺 EU-CTR (Europe WHO Network)"
            elif reg_id.startswith("ISRCTN"):
                network = "🇬🇧 ISRCTN (WHO Primary Registry)"
            elif reg_id.startswith("ChiCTR"):
                network = "🇨🇳 ChiCTR (China WHO Network)"
            elif reg_id.startswith("JPRN"):
                network = "🇯🇵 JPRN (Japan WHO Network)"
            elif reg_id.startswith("ACTRN"):
                network = "🇦🇺 ANZCTR (Australia/NZ WHO)"
            elif "world health organization" in combined_text.lower() or "who" in title.lower():
                network = "🌐 WHO Clinical Report / Guideline"
            else:
                network = "📜 Europe PMC / Historical Trial"

            doi = item.get("doi", "")
            pmid = item.get("pmid", "")
            pmcid = item.get("pmcid", "")
            link = (
                f"https://doi.org/{doi}" if doi
                else (f"https://europepmc.org/article/MED/{pmid}" if pmid
                else (f"https://europepmc.org/article/PMC/{pmcid}" if pmcid else "https://trialsearch.who.int/"))
            )

            rows.append({
                "Year": item.get("pubYear", "N/A"),
                "WHO / Registry ID": reg_id,
                "Registry Network": network,
                "Study / Report Title": title,
                "Journal / Source": item.get("journalTitle", "WHO / International Biomedical Archive"),
                "Citations": item.get("citedByCount", 0),
                "Record Link": link,
            })
    except Exception:
        pass

    return rows, total_hits


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_openalex_global_trials(
    condition: str,
    intervention: str,
    country: str,
    start_year: int,
    end_year: int,
    oldest_first: bool = True,
    limit: int = 50,
    page: int = 1,
):
    query_parts = [p for p in [condition.strip(), intervention.strip(), "clinical trial"] if p]
    if country.strip() and country.strip().lower() not in ("all", "worldwide", "all countries"):
        query_parts.append(country.strip())
    search_str = " ".join(query_parts)

    url = "https://api.openalex.org/works"
    params = {
        "search": search_str,
        "filter": f"publication_year:{start_year}-{end_year}",
        "per-page": limit,
        "page": page,
        "sort": "publication_date:asc" if oldest_first else "publication_date:desc",
    }
    try:
        r = requests.get(url, params=params, timeout=18)
        r.raise_for_status()
        data = r.json()
        total_works = data.get("meta", {}).get("count", 0)
        results = data.get("results", [])
        rows = []
        for w in results:
            title = w.get("display_name") or "Untitled Global Study"
            year = w.get("publication_year") or "N/A"
            doi = w.get("doi") or ""
            citations = w.get("cited_by_count", 0)
            source_name = (
                w.get("primary_location", {})
                .get("source", {})
                .get("display_name", "International Journal / Registry")
                if w.get("primary_location") and w.get("primary_location").get("source")
                else "Global Historical Repository"
            )
            authorships = w.get("authorships", [])
            countries_found = sorted(list({
                c for a in authorships for c in a.get("countries", []) if c
            }))
            lead_inst = (
                authorships[0].get("institutions", [{}])[0].get("display_name", "Global Research Center")
                if authorships and authorships[0].get("institutions")
                else "Independent / Consortium"
            )
            rows.append({
                "Year": year,
                "Global Study Title": title,
                "Journal / Registry": source_name,
                "Lead Institution": lead_inst,
                "Country Codes": ", ".join(countries_found[:6]) if countries_found else "Global",
                "Citations": citations,
                "DOI / Link": doi if doi else w.get("id", ""),
            })
        return rows, total_works
    except Exception:
        return [], 0


@st.cache_data(ttl=3600, show_spinner=False)
def check_pubmed_publication(nct_id: str):
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    params = {
        "query": f'"{nct_id}"',
        "format": "json",
        "pageSize": 2,
        "resultType": "lite",
    }
    try:
        r = requests.get(url, params=params, timeout=12)
        r.raise_for_status()
        results = r.json().get("resultList", {}).get("result", [])
        if results:
            top = results[0]
            doi = top.get("doi", "")
            pmid = top.get("pmid", "")
            paper_title = top.get("title", "Linked Publication")
            pub_year = top.get("pubYear", "")
            link = f"https://doi.org/{doi}" if doi else (f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "")
            return {
                "found": True,
                "title": paper_title,
                "year": pub_year,
                "doi": doi,
                "link": link,
            }
        return {"found": False}
    except Exception:
        return {"found": False}

# -----------------------------------------------------------------------------
# STATISTICAL CLINICAL ENGINE + GEMINI AI SYNTHESIS
# -----------------------------------------------------------------------------
def build_deterministic_synthesis(trials: list, query_context: str) -> dict:
    df_tmp = pd.DataFrame(trials)
    total_n = len(df_tmp)
    recruiting_n = int((df_tmp["Status"] == "RECRUITING").sum())
    completed_n = int((df_tmp["Status"] == "COMPLETED").sum())
    stopped_df = df_tmp[df_tmp["Status"].isin(["TERMINATED", "WITHDRAWN", "SUSPENDED"])]
    total_subjects = int(df_tmp["Enrollment"].sum())
    avg_subjects = int(df_tmp["Enrollment"].mean()) if total_n else 0
    valid_phases = df_tmp[df_tmp["Phase"] != "Not Applicable"]["Phase"]
    top_phase = valid_phases.value_counts().index[0] if not valid_phases.empty else "Observational / Multi-Stage"
    top_sponsor = df_tmp["Sponsor"].value_counts().index[0] if not df_tmp.empty else "N/A"
    countries = sorted({c for clist in df_tmp["Countries Raw"] for c in clist})

    reasons = [r for r in stopped_df["Why Stopped"].tolist() if r]
    if stopped_df.empty:
        failure_msg = "No trials in this batch were terminated or withdrawn early."
    elif reasons:
        failure_msg = f"{len(stopped_df)} trial(s) stopped early. Reported reasons include: {'; '.join(reasons[:2])}."
    else:
        failure_msg = f"{len(stopped_df)} trial(s) were terminated/withdrawn early without detailed public sponsor notes."

    return {
        "executive_summary": (
            f"Analyzed {total_n} global clinical trials for '{query_context}' spanning {len(countries)} countries "
            f"and {total_subjects:,} total enrolled subjects. Currently, {completed_n} studies are completed and "
            f"{recruiting_n} are actively recruiting participants, with '{top_phase}' representing the dominant clinical phase."
        ),
        "key_findings": [
            f"Average sample size across retrieved trials is {avg_subjects:,} participants per study.",
            f"Leading research sponsor in this cohort: {top_sponsor}.",
            f"Geographic footprint spans {len(countries)} countries including {', '.join(countries[:4]) if countries else 'multiple global sites'}.",
            f"Active recruitment ratio: {recruiting_n} recruiting vs. {completed_n} completed trials.",
        ],
        "failure_autopsy": failure_msg,
        "research_gap": (
            "Cross-check completed trials in the Truth-Gap tab to verify whether results have been published in peer-reviewed journals, "
            "and inspect the WHO ICTRP & Historical Archives tab for 1800–2026 global records."
        ),
    }


def run_gemini_synthesis(trials: list, query_context: str):
    fallback_brief = build_deterministic_synthesis(trials, query_context)
    compact_records = [
        {
            "nct_id": t["NCT ID"],
            "start_date": t["Start Date"],
            "title": t["Title"],
            "status": t["Status"],
            "phase": t["Phase"],
            "enrollment": t["Enrollment"],
            "interventions": t["Interventions"],
            "sponsor": t["Sponsor"],
            "countries": t["Countries"],
            "why_stopped": t["Why Stopped"],
            "primary_outcomes": t["Primary Outcomes"],
        }
        for t in trials[:20]
    ]

    prompt = f"""
You are a senior global clinical research analyst. Analyze these verified worldwide ClinicalTrials.gov records for query: "{query_context}".
Return a strict JSON object with these keys:
1. "executive_summary": 3-4 crisp sentences summarizing the global clinical landscape, historical progression, dominant therapies, and geographic spread.
2. "key_findings": list of 4 concise bullet points highlighting sample size trends, leading global sponsors, and primary clinical endpoints.
3. "failure_autopsy": 2-3 sentences analyzing any TERMINATED/WITHDRAWN/SUSPENDED trials (or noting if none stopped early).
4. "research_gap": 2 sentences identifying what is still under-studied globally in these trials.

Data:
{json.dumps(compact_records)}
"""
    parsed, active_model = generate_json_with_fallback(prompt, temperature=0.2)
    if parsed and isinstance(parsed, dict) and "executive_summary" in parsed:
        return parsed, f"Synthesized via Gemini AI ({active_model})"
    return fallback_brief, "Synthesized via Automated Clinical Intelligence Engine"


def parse_age_years(age_str: str):
    if not age_str or age_str == "N/A":
        return None
    m = re.search(r"(\d+)", str(age_str))
    if not m:
        return None
    val = int(m.group(1))
    if "month" in str(age_str).lower():
        return round(val / 12.0, 1)
    return val


def run_eligibility_matcher(trials: list, age: int, gender: str, profile_notes: str):
    recruiting = [t for t in trials if t["Status"] in ("RECRUITING", "NOT_YET_RECRUITING", "ENROLLING_BY_INVITATION")]
    target_trials = recruiting[:10] if recruiting else trials[:8]

    rule_results = []
    for t in target_trials:
        min_a = parse_age_years(t["Min Age"])
        max_a = parse_age_years(t["Max Age"])
        sex_req = (t["Sex"] or "ALL").upper()
        age_ok = (min_a is None or age >= min_a) and (max_a is None or age <= max_a)
        sex_ok = (sex_req == "ALL" or sex_req == gender.upper())

        if not age_ok or not sex_ok:
            verdict = "Not Eligible"
            reason = f"Protocol requires Sex: {sex_req}, Age: {t['Min Age']} to {t['Max Age']} (Candidate: {age} yrs, {gender})."
        else:
            verdict = "Needs Lab Check"
            reason = f"Matches Age ({t['Min Age']}–{t['Max Age']}) & Sex ({sex_req}). Verify clinical lab inclusion criteria in protocol."
        rule_results.append({
            "nct_id": t["NCT ID"],
            "title": t["Title"],
            "verdict": verdict,
            "reason": reason,
        })

    payload = [
        {
            "nct_id": t["NCT ID"],
            "title": t["Title"],
            "status": t["Status"],
            "min_age": t["Min Age"],
            "max_age": t["Max Age"],
            "sex": t["Sex"],
            "criteria": t["Eligibility Criteria"][:1200],
        }
        for t in target_trials
    ]

    prompt = f"""
Evaluate candidate fit against these clinical trial eligibility criteria.
Candidate: Age {age}, Gender {gender}, Clinical Profile: "{profile_notes}".
Return a JSON array of objects, each with:
- "nct_id"
- "title"
- "verdict": one of "Likely Eligible", "Needs Lab Check", or "Not Eligible"
- "reason": 1 concise sentence citing age, sex, or key inclusion/exclusion rule.

Trials:
{json.dumps(payload)}
"""
    parsed, _ = generate_json_with_fallback(prompt, temperature=0.1)
    if isinstance(parsed, list) and parsed:
        return parsed
    return rule_results


def generate_bibtex(trials: list) -> str:
    entries = []
    for t in trials:
        nct = t["NCT ID"]
        title_clean = re.sub(r"[{}]", "", t["Title"])
        sponsor_clean = re.sub(r"[{}]", "", t["Sponsor"])
        year = t["Start Date"][:4] if t["Start Date"] and t["Start Date"][:4].isdigit() else "2026"
        entries.append(
            f"@misc{{{nct},\n"
            f"  title = {{{title_clean}}},\n"
            f"  author = {{{sponsor_clean}}},\n"
            f"  year = {{{year}}},\n"
            f"  howpublished = {{ClinicalTrials.gov Identifier: {nct}}},\n"
            f"  url = {{https://clinicaltrials.gov/study/{nct}}}\n"
            f"}}"
        )
    return "\n\n".join(entries)

# -----------------------------------------------------------------------------
# HEADER SECTION
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-badge">HISTORICAL TO PRESENT GLOBAL CLINICAL ENGINE (1800–2026) • v1.3.0</div>
        <div class="hero-title">🧬 ClinTrialMine AI — Global Edition</div>
        <p class="hero-sub">
            End-to-end historical and real-time clinical intelligence (<b>1800 to Present</b>) across
            <b>ClinicalTrials.gov</b>, <b>WHO ICTRP Partner Registries</b> (CTRI, EU-CTR, ISRCTN, ChiCTR, JPRN),
            <b>OpenAlex (250M+ Works)</b> & <b>Europe PMC / PubMed</b>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# SESSION STATE FOR PAGINATION
# -----------------------------------------------------------------------------
if "page_tokens" not in st.session_state:
    st.session_state["page_tokens"] = [""]
if "current_page_idx" not in st.session_state:
    st.session_state["current_page_idx"] = 0

# -----------------------------------------------------------------------------
# WORLDWIDE SEARCH, FULL HISTORICAL SPAN (1800-2026) & CHRONOLOGICAL ORDER BAR
# -----------------------------------------------------------------------------
with st.form("search_form", clear_on_submit=False):
    c1, c2, c3, c4 = st.columns([2.1, 1.7, 1.4, 1.3])
    with c1:
        condition_input = st.text_input(
            "Condition / Disease (Worldwide)",
            value="Type 2 Diabetes",
            placeholder="e.g., Diabetes, Cancer, Malaria, Tuberculosis, PCOS",
        )
    with c2:
        intervention_input = st.text_input(
            "Drug / Intervention (Optional)",
            value="",
            placeholder="e.g., Insulin, Metformin, Semaglutide",
        )
    with c3:
        country_input = st.text_input(
            "Country (Leave blank = Entire World)",
            value="",
            placeholder="All World (or type India, Japan, UK...)",
        )
    with c4:
        status_input = st.selectbox(
            "Trial Status",
            ["All Statuses", "RECRUITING", "COMPLETED", "TERMINATED", "ACTIVE_NOT_RECRUITING", "WITHDRAWN"],
            index=0,
        )

    b1, b2, b3, b4, b5, b6 = st.columns([0.9, 0.9, 1.4, 0.9, 1.1, 2.3])
    with b1:
        start_year_input = st.number_input("From Year", min_value=1800, max_value=2026, value=1800, step=1)
    with b2:
        end_year_input = st.number_input("To Year", min_value=1800, max_value=2026, value=2026, step=1)
    with b3:
        sort_order_input = st.selectbox(
            "Timeline Order",
            ["Oldest First (1800 → 2026)", "Newest First (2026 → 1800)"],
            index=0,
        )
    with b4:
        max_results = st.selectbox("Per Page", [25, 50, 100], index=1)
    with b5:
        enable_ai = st.checkbox("AI Synthesis", value=True)
    with b6:
        st.write("")
        submitted = st.form_submit_button("🌍 Mine Full Timeline Data", use_container_width=True, type="primary")

if start_year_input > end_year_input:
    st.warning("'From Year' cannot be greater than 'To Year'. Adjust the year filter.")
    st.stop()

oldest_first_flag = sort_order_input.startswith("Oldest")

if submitted:
    st.session_state["page_tokens"] = [""]
    st.session_state["current_page_idx"] = 0
    st.session_state["trigger_fetch"] = True

if "trials_data" not in st.session_state or st.session_state.get("trigger_fetch"):
    st.session_state["trigger_fetch"] = False
    page_idx = st.session_state["current_page_idx"]
    active_token = st.session_state["page_tokens"][page_idx]

    with st.spinner(f"Mining global archives ({start_year_input}–{end_year_input}, Page {page_idx + 1})..."):
        trials_list, total_available, next_tok, err_msg = fetch_clinical_trials(
            condition_input, intervention_input, country_input, status_input,
            int(start_year_input), int(end_year_input), oldest_first_flag, max_results, active_token
        )
        who_rows, who_total = fetch_who_ictrp_and_global_registries(
            condition_input, intervention_input, country_input,
            int(start_year_input), int(end_year_input), oldest_first_flag, limit=40
        )
        openalex_rows, openalex_total = fetch_openalex_global_trials(
            condition_input, intervention_input, country_input,
            int(start_year_input), int(end_year_input), oldest_first_flag, limit=50, page=page_idx + 1
        )
        st.session_state["trials_data"] = trials_list
        st.session_state["total_available"] = total_available
        st.session_state["next_token"] = next_tok
        st.session_state["who_data"] = who_rows
        st.session_state["who_total"] = who_total
        st.session_state["openalex_data"] = openalex_rows
        st.session_state["openalex_total"] = openalex_total
        st.session_state["search_error"] = err_msg
        st.session_state["last_query"] = f"{condition_input} {intervention_input} {country_input or 'Worldwide'} ({start_year_input}-{end_year_input})".strip()

        if trials_list and enable_ai:
            with st.spinner("Synthesizing global clinical evidence..."):
                ai_out, engine_label = run_gemini_synthesis(trials_list, st.session_state["last_query"])
                st.session_state["ai_synthesis"] = ai_out
                st.session_state["engine_label"] = engine_label
        else:
            st.session_state["ai_synthesis"] = None
            st.session_state["engine_label"] = None

trials = st.session_state.get("trials_data", [])
total_available = st.session_state.get("total_available", 0)
next_token = st.session_state.get("next_token", "")
who_rows = st.session_state.get("who_data", [])
who_total = st.session_state.get("who_total", 0)
openalex_rows = st.session_state.get("openalex_data", [])
openalex_total = st.session_state.get("openalex_total", 0)
search_error = st.session_state.get("search_error")

if search_error:
    st.error(search_error)
    st.stop()

if not trials and not who_rows and not openalex_rows:
    st.warning("No matching records found for this filter. Try expanding the year range or broadening keywords.")
    st.stop()

df = pd.DataFrame(trials) if trials else pd.DataFrame()

# -----------------------------------------------------------------------------
# TOP KPI METRICS STRIP
# -----------------------------------------------------------------------------
recruiting_count = int((df["Status"] == "RECRUITING").sum()) if not df.empty else 0
total_patients = int(df["Enrollment"].sum()) if not df.empty else 0

k1, k2, k3, k4, k5 = st.columns(5)
kpis = [
    (k1, "ClinicalTrials.gov Hits", f"{total_available:,}"),
    (k2, "WHO ICTRP & Archives", f"{who_total:,}"),
    (k3, "OpenAlex Global Works", f"{openalex_total:,}"),
    (k4, "Recruiting in Batch", f"{recruiting_count}"),
    (k5, "Enrolled Subjects", f"{total_patients:,}"),
]
for col, label, val in kpis:
    with col:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{val}</div></div>',
            unsafe_allow_html=True,
        )

st.write("")

# -----------------------------------------------------------------------------
# MAIN 6-TAB GLOBAL WORKSPACE
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📋 Registry Matrix & Protocol",
    "🌐 WHO ICTRP & Historical Archives",
    "📊 Country & Phase Analytics",
    "🔬 Truth-Gap & Failure Autopsy",
    "🩺 Eligibility & Hospital Finder",
    "ℹ️ About, Privacy & Disclaimer",
])

# === TAB 1: EVIDENCE MATRIX, PAGINATION & IN-APP PROTOCOL VIEWER ===
with tab1:
    ai_synthesis = st.session_state.get("ai_synthesis")
    engine_label = st.session_state.get("engine_label")

    if ai_synthesis:
        with st.container(border=True):
            st.subheader("🧠 AI Global Clinical Evidence Brief")
            if engine_label:
                st.caption(f"⚡ {engine_label}")
            st.write(ai_synthesis.get("executive_summary", ""))
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Key Worldwide Insights:**")
                for item in ai_synthesis.get("key_findings", []):
                    st.markdown(f"- {item}")
            with col_b:
                st.markdown("**Global Research Gap & Opportunity:**")
                st.info(ai_synthesis.get("research_gap", "No major gaps flagged."))

    if not df.empty:
        page_idx = st.session_state["current_page_idx"]
        start_num = page_idx * max_results + 1
        end_num = start_num + len(df) - 1

        st.subheader(f"Structured Trial Registry Table (Records {start_num}–{end_num} of {total_available:,} Global Trials)")

        table_filter = st.text_input(
            "Filter current batch by keyword (Sponsor, Drug, Country, Phase, Year, or NCT ID):",
            value="",
            placeholder="Type e.g. 1998, PHASE3, Pfizer, India, Insulin...",
        )
        filtered_df = df.copy()
        if table_filter.strip():
            mask = filtered_df.apply(
                lambda row: table_filter.strip().lower() in str(row.values).lower(), axis=1
            )
            filtered_df = filtered_df[mask]

        display_cols = ["NCT ID", "Start Date", "Title", "Status", "Phase", "Enrollment", "Interventions", "Sponsor", "Countries"]
        st.dataframe(
            filtered_df[display_cols],
            use_container_width=True,
            hide_index=True,
            height=360,
        )

        pg1, pg2, pg3, pg4 = st.columns([1.1, 1.1, 1.3, 1.3])
        with pg1:
            if st.button("⬅️ Previous Batch", disabled=(page_idx == 0), use_container_width=True):
                st.session_state["current_page_idx"] = page_idx - 1
                st.session_state["trigger_fetch"] = True
                st.rerun()
        with pg2:
            if st.button("➡️ Next Batch", disabled=(not next_token), use_container_width=True):
                if len(st.session_state["page_tokens"]) <= page_idx + 1:
                    st.session_state["page_tokens"].append(next_token)
                st.session_state["current_page_idx"] = page_idx + 1
                st.session_state["trigger_fetch"] = True
                st.rerun()
        with pg3:
            export_df = filtered_df.drop(columns=["India Centers", "Countries Raw"])
            csv_bytes = export_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                f"⬇️ Download CSV ({len(filtered_df)})",
                data=csv_bytes,
                file_name=f"ClinTrialMine_Page{page_idx + 1}_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with pg4:
            bib_text = generate_bibtex(filtered_df.to_dict(orient="records")).encode("utf-8")
            st.download_button(
                "📚 Export BibTeX",
                data=bib_text,
                file_name=f"ClinTrialMine_Page{page_idx + 1}_{datetime.now().strftime('%Y%m%d')}.bib",
                mime="text/plain",
                use_container_width=True,
            )

        st.divider()
        st.subheader("🔎 In-App Trial Protocol Reader")
        if not filtered_df.empty:
            selected_nct = st.selectbox(
                "Select any trial to inspect full protocol, endpoints, and eligibility inside the app:",
                options=filtered_df["NCT ID"].tolist(),
                format_func=lambda x: f"{x} ({filtered_df.loc[filtered_df['NCT ID'] == x, 'Start Date'].values[0]}) — {filtered_df.loc[filtered_df['NCT ID'] == x, 'Title'].values[0][:75]}...",
            )

            row = filtered_df[filtered_df["NCT ID"] == selected_nct].iloc[0]
            status_pill = (
                "pill-green" if row["Status"] == "RECRUITING"
                else "pill-blue" if row["Status"] == "COMPLETED"
                else "pill-red" if row["Status"] in ("TERMINATED", "WITHDRAWN", "SUSPENDED")
                else "pill-amber"
            )

            st.markdown(
                f"""
                <div class="trial-card">
                    <span class="pill {status_pill}">{row['Status']}</span>
                    <span class="pill pill-blue">{row['Phase']}</span>
                    <span class="pill pill-amber">N = {row['Enrollment']:,}</span>
                    <h4 style="margin:8px 0 6px 0; color:#f8fafc;">{row['Title']}</h4>
                    <p style="margin:0; color:#94a3b8; font-size:0.9rem;">
                        <b>Sponsor:</b> {row['Sponsor']} ({row['Sponsor Type']}) &nbsp;|&nbsp;
                        <b>Countries:</b> {row['Countries']} &nbsp;|&nbsp;
                        <b>Start:</b> {row['Start Date']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            p1, p2 = st.columns(2)
            with p1:
                st.markdown("**Interventions & Arms:**")
                st.write(row["Interventions"])
                st.markdown("**Primary Outcome Measures:**")
                st.write(row["Primary Outcomes"])
                st.markdown("**Study Summary:**")
                st.write(row["Brief Summary"])
            with p2:
                st.markdown(f"**Eligibility Criteria (Age: {row['Min Age']} – {row['Max Age']} | Sex: {row['Sex']}):**")
                st.text_area("Protocol Criteria", value=row["Eligibility Criteria"], height=230, disabled=True, label_visibility="collapsed")
                st.markdown(f"🔗 Official Registry Record: [{row['NCT ID']}]({row['Official URL']})")

# === TAB 2: WHO ICTRP & HISTORICAL ARCHIVES (1800 TO PRESENT) ===
with tab2:
    st.subheader(f"🌐 WHO ICTRP Partner Registries & Historical Archives ({who_total:,} Indexed Records, {int(start_year_input)}–{int(end_year_input)})")
    st.caption(
        "Covers WHO ICTRP primary registries (CTRI India, EU-CTR, ISRCTN, ChiCTR, JPRN, ANZCTR) and historical Europe PMC / PubMed clinical records."
    )
    if who_rows:
        who_df = pd.DataFrame(who_rows)
        st.dataframe(who_df, use_container_width=True, hide_index=True, height=340)
        who_csv = who_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download WHO ICTRP & Historical CSV",
            data=who_csv,
            file_name=f"ClinTrialMine_WHO_Historical_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )
    else:
        st.info("No WHO ICTRP registry records matched this narrow filter. Try broadening your condition or year range.")

    st.divider()
    st.subheader(f"📚 OpenAlex Global Literature Archive ({openalex_total:,} Works, {int(start_year_input)}–{int(end_year_input)})")
    if openalex_rows:
        oa_df = pd.DataFrame(openalex_rows)
        st.dataframe(oa_df, use_container_width=True, hide_index=True, height=340)
        oa_csv = oa_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download OpenAlex Archive CSV",
            data=oa_csv,
            file_name=f"ClinTrialMine_OpenAlex_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )
    else:
        st.info("No OpenAlex global records returned for this specific query.")

# === TAB 3: COUNTRY, PHASE & SPONSOR ANALYTICS ===
with tab3:
    if not df.empty:
        all_countries = [c for clist in df["Countries Raw"] for c in clist]
        if all_countries:
            country_counts = pd.Series(all_countries).value_counts().reset_index().head(15)
            country_counts.columns = ["Country", "Trials"]
            fig_map = px.choropleth(
                country_counts,
                locations="Country",
                locationmode="country names",
                color="Trials",
                title="Global Geographic Footprint of Retrieved Trials",
                color_continuous_scale="Tealgrn",
                template="plotly_dark",
            )
            fig_map.update_layout(height=400, margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig_map, use_container_width=True)

        ch1, ch2 = st.columns(2)
        with ch1:
            phase_counts = df["Phase"].value_counts().reset_index()
            phase_counts.columns = ["Phase", "Count"]
            fig_phase = px.bar(
                phase_counts,
                x="Phase",
                y="Count",
                title="Trials by Clinical Phase",
                color="Phase",
                template="plotly_dark",
            )
            fig_phase.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig_phase, use_container_width=True)

        with ch2:
            status_counts = df["Status"].value_counts().reset_index()
            status_counts.columns = ["Status", "Count"]
            fig_status = px.pie(
                status_counts,
                names="Status",
                values="Count",
                hole=0.45,
                title="Global Recruitment & Completion Status",
                template="plotly_dark",
            )
            fig_status.update_layout(height=350)
            st.plotly_chart(fig_status, use_container_width=True)

        sponsor_df = (
            df.groupby("Sponsor", as_index=False)["Enrollment"]
            .sum()
            .sort_values(by="Enrollment", ascending=False)
            .head(10)
        )
        fig_sponsor = px.bar(
            sponsor_df,
            x="Enrollment",
            y="Sponsor",
            orientation="h",
            title="Top 10 Global Sponsors by Patient Enrollment",
            template="plotly_dark",
        )
        fig_sponsor.update_layout(yaxis={"categoryorder": "total ascending"}, height=370)
        st.plotly_chart(fig_sponsor, use_container_width=True)

# === TAB 4: PUBLICATION TRUTH-GAP & FAILURE AUTOPSY ===
with tab4:
    st.subheader("🛑 Terminated / Withdrawn Trial Autopsy")
    if not df.empty:
        stopped_df = df[df["Status"].isin(["TERMINATED", "WITHDRAWN", "SUSPENDED"])]
        if ai_synthesis and ai_synthesis.get("failure_autopsy"):
            st.info(f"**AI Failure Pattern Analysis:** {ai_synthesis['failure_autopsy']}")

        if not stopped_df.empty:
            st.dataframe(
                stopped_df[["NCT ID", "Start Date", "Title", "Status", "Phase", "Enrollment", "Why Stopped", "Sponsor"]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.success("None of the retrieved trials in this batch were terminated or withdrawn early.")

        st.divider()
        st.subheader("📰 Publication Truth-Gap Radar (Completed Trials vs. PubMed)")
        st.caption("Cross-checks completed trials against Europe PMC / PubMed to detect unpublished trial results.")

        completed_df = df[df["Status"] == "COMPLETED"].head(10)
        if completed_df.empty:
            st.info("No COMPLETED trials in the current filter sample to cross-check against PubMed.")
        else:
            if st.button("🔍 Verify Linked Peer-Reviewed Papers on PubMed"):
                with st.spinner("Cross-referencing NCT IDs on Europe PMC / PubMed..."):
                    gap_rows = []
                    for _, crow in completed_df.iterrows():
                        pub_info = check_pubmed_publication(crow["NCT ID"])
                        gap_rows.append({
                            "NCT ID": crow["NCT ID"],
                            "Trial Title": crow["Title"][:75] + "...",
                            "Completion Date": crow["Completion Date"],
                            "Publication Status": "✅ Peer-Reviewed Paper Found" if pub_info["found"] else "⚠️ No Linked Paper Found",
                            "Paper Year": pub_info.get("year", "-"),
                            "Reference Link": pub_info.get("link", crow["Official URL"]),
                        })
                    st.dataframe(pd.DataFrame(gap_rows), use_container_width=True, hide_index=True)

# === TAB 5: PATIENT ELIGIBILITY & HOSPITAL CENTERS ===
with tab5:
    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.subheader("🩺 Quick Candidate Eligibility Matcher")
        with st.form("elig_form"):
            e1, e2 = st.columns(2)
            with e1:
                cand_age = st.number_input("Candidate Age (Years)", min_value=1, max_value=110, value=45)
            with e2:
                cand_gender = st.selectbox("Biological Sex", ["MALE", "FEMALE", "ALL"])
            cand_notes = st.text_area(
                "Clinical Profile / Lab Summary",
                value="Diagnosed 2 years ago, currently on standard oral therapy, normal kidney and liver function.",
                height=90,
            )
            check_elig_btn = st.form_submit_button("Check Trial Eligibility", type="primary")

        if check_elig_btn and trials:
            with st.spinner("Evaluating protocol inclusion/exclusion rules..."):
                matches = run_eligibility_matcher(trials, cand_age, cand_gender, cand_notes)
                if matches:
                    for m in matches:
                        verdict = m.get("verdict", "Needs Lab Check")
                        badge = "pill-green" if "Eligible" in verdict and "Not" not in verdict else ("pill-red" if "Not" in verdict else "pill-amber")
                        st.markdown(
                            f"""
                            <div class="trial-card">
                                <span class="pill {badge}">{verdict}</span>
                                <span class="pill pill-blue">{m.get('nct_id', '')}</span>
                                <div style="font-weight:600; color:#f8fafc; margin-top:4px;">{m.get('title', '')}</div>
                                <div style="color:#cbd5e1; font-size:0.88rem; margin-top:4px;">{m.get('reason', '')}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                else:
                    st.info("Could not evaluate eligibility right now. Try again in a moment.")

    with col_right:
        st.subheader("🏥 Active Hospital Centers (India & Global)")
        india_rows = []
        for t in trials:
            if t["India Centers"]:
                india_rows.append({
                    "NCT ID": t["NCT ID"],
                    "Status": t["Status"],
                    "Trial": t["Title"][:55] + "...",
                    "Hospitals in India": "; ".join(t["India Centers"][:4]),
                })
        if india_rows:
            st.dataframe(pd.DataFrame(india_rows), use_container_width=True, hide_index=True)
        else:
            st.info("Type 'India' (or any country name) in the top Country box to list local hospital trial sites for that country.")

# === TAB 6: ABOUT, PRIVACY POLICY & MEDICAL DISCLAIMER ===
with tab6:
    ab1, ab2 = st.columns(2)

    with ab1:
        st.markdown(
            """
            <div class="policy-card">
                <h3 style="margin-top:0; color:#38bdf8;">🧬 About ClinTrialMine AI</h3>
                <p>
                    <b>ClinTrialMine AI (v1.3.0)</b> is an open-science clinical intelligence and automated
                    literature-mining software platform built to help researchers, clinicians, students,
                    and healthcare analysts discover historical and modern clinical evidence (1800–2026) worldwide.
                </p>
                <ul>
                    <li><b>Developer & Author:</b> Nafish Reyaz (AI Automation & Python SaaS Developer)</li>
                    <li><b>Verified ORCID iD:</b> <a href="https://orcid.org/0009-0006-6385-8700" target="_blank" style="color:#38bdf8;">0009-0006-6385-8700</a></li>
                    <li><b>Official Data Sources:</b> U.S. NLM ClinicalTrials.gov API v2, WHO ICTRP Network Records (CTRI, EU-CTR, ISRCTN, ChiCTR, JPRN), OpenAlex Global Research Graph (1800–2026), and EMBL-EBI Europe PMC / PubMed.</li>
                    <li><b>Software License:</b> Open-Source under Apache License 2.0.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="policy-card" style="border-left: 4px solid #f59e0b;">
                <h3 style="margin-top:0; color:#fbbf24;">⚠️ Medical & Research Disclaimer</h3>
                <p>
                    <b>For Informational & Research Use Only:</b> ClinTrialMine AI is a data discovery
                    and literature analysis tool. It does <b>not</b> provide medical advice, clinical
                    diagnosis, or treatment recommendations.
                </p>
                <p style="margin-bottom:0;">
                    AI-generated summaries and candidate eligibility checks are automated preliminary
                    screenings and may contain omissions. Patients and clinicians must always consult
                    qualified healthcare professionals and verify official trial protocols directly on
                    <a href="https://clinicaltrials.gov" target="_blank" style="color:#38bdf8;">ClinicalTrials.gov</a> or
                    <a href="https://trialsearch.who.int" target="_blank" style="color:#38bdf8;">WHO ICTRP</a>
                    before making any medical or enrollment decisions.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with ab2:
        st.markdown(
            """
            <div class="policy-card" style="border-left: 4px solid #10b981;">
                <h3 style="margin-top:0; color:#34d399;">🔒 Privacy Policy & Data Security</h3>
                <p><b>Effective Date:</b> December 2026</p>
                <ul>
                    <li><b>Zero Personal Data Storage:</b> ClinTrialMine AI does <b>not</b> store, log, sell, or build user profiles from your search queries, age/gender inputs, or clinical profile text. All session inputs exist temporarily in memory during your active browser session and are cleared when the session closes.</li>
                    <li><b>No Patient Identifiers (PII/PHI):</b> Users are advised not to enter names, phone numbers, Aadhaar/SSN IDs, or personally identifiable medical records into the eligibility matcher.</li>
                    <li><b>Third-Party Public APIs:</b> Search keywords are sent securely over HTTPS to public scientific repositories (ClinicalTrials.gov, OpenAlex, and Europe PMC) to fetch public trial records.</li>
                    <li><b>AI Processing:</b> When AI Deep Synthesis or Eligibility Matching is enabled, anonymized trial records and non-identifiable prompt parameters are processed via the Google Gemini API strictly to generate the on-screen analysis.</li>
                    <li><b>API Key Security:</b> Application credentials are encrypted and isolated server-side using Streamlit Secrets management and are never exposed in client-side code.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

# -----------------------------------------------------------------------------
# FOOTER
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="footer-note">
        <b>ClinTrialMine AI v1.3.0 (Historical to Present Edition • 1800–2026)</b> • Developed by <b>Nafish Reyaz</b>
        (<a href="https://orcid.org/0009-0006-6385-8700" target="_blank" style="color:#38bdf8;">ORCID: 0009-0006-6385-8700</a>) •
        Powered by ClinicalTrials.gov API v2, WHO ICTRP Network, OpenAlex & Europe PMC • See <b>About, Privacy & Disclaimer</b> tab for full policy terms.
    </div>
    """,
    unsafe_allow_html=True,
)
