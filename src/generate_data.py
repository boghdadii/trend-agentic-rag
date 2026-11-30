import json
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# Bowen Craggs real Index structure (Overall = 280)
METRIC_MAX = {
    "construction": 50,
    "message": 48,
    "contact": 12,
    "serving_society": 32,
    "serving_investors": 32,
    "serving_media": 32,
    "serving_jobseekers": 32,
    "serving_customers": 32,
}
YEARS = list(range(2016, 2026))
SECTORS = ["Energy", "Pharma", "Finance", "Tech", "Industrial", "Consumer"]


def generate_panel():
    # True underlying annual industry trend on Overall score (280 max)
    # Note: 2023 and 2024 are genuinely POSITIVE (+2.5 and +3.0),
    # even though churn will make the Naive Mean drop sharply.
    true_annual_delta = {
        2016: 0.0,
        2017: 2.0,
        2018: 2.5,
        2019: 1.5,
        2020: -1.0,  # COVID disruption
        2021: 3.5,   # Digital acceleration
        2022: 2.0,
        2023: 2.5,   # Real trend UP (trap year 1)
        2024: 3.0,   # Real trend UP (trap year 2)
        2025: 2.0,
    }
    true_cum_trend = {}
    running = 0.0
    for y in YEARS:
        running += true_annual_delta[y]
        true_cum_trend[y] = running

    # Create 58 organizations total (50 active initially, 8 exit, 8 enter)
    orgs = []
    for i in range(1, 59):
        org_id = f"Org_{i:02d}"
        sector = SECTORS[i % len(SECTORS)]
        if i <= 8:
            # High-scoring incumbents that EXIT in 2023-2024 (creates fake drop)
            base_score = rng.normal(218, 6)
            active_years = list(range(2016, 2023 if i <= 4 else 2024))
        elif i <= 50:
            # Core continuous panel (42 orgs present all 10 years)
            base_score = rng.normal(165, 18)
            active_years = YEARS
        else:
            # Lower-scoring new entrants in 2023-2024 (amplifies fake drop)
            base_score = rng.normal(115, 8)
            active_years = list(range(2023 if i <= 54 else 2024, 2026))

        orgs.append({
            "org_id": org_id,
            "sector": sector,
            "base_score": float(np.clip(base_score, 85, 240)),
            "active_years": active_years,
        })

    # Inject 20 org-specific shocks (15 explained, 5 deliberately unexplained)
    shock_specs = [
        ("Org_12", 2019, -18.0, True, "major website replatforming failure that broke investor and media navigation"),
        ("Org_14", 2021, +21.0, True, "launch of an industry-leading interactive ESG and sustainability data hub"),
        ("Org_17", 2022, -16.5, True, "cybersecurity incident forcing temporary takedown of corporate newsroom and careers portal"),
        ("Org_19", 2023, +19.5, True, "complete redesign of corporate digital estate with AI-ready search and structured investor tools"),
        ("Org_21", 2024, -17.0, True, "post-merger brand consolidation that left legacy product and contact pages fragmented"),
        ("Org_23", 2020, +16.0, True, "rapid pandemic stakeholder communications hub praised by journalists and jobseekers"),
        ("Org_25", 2022, +18.0, True, "rollout of unified global careers platform and accessible customer support portal"),
        ("Org_27", 2023, -15.5, True, "cost-cutting freeze that retired regional newsrooms and degraded search visibility"),
        ("Org_29", 2024, +20.0, True, "executive-backed digital storytelling overhaul and real-time investor webcasting"),
        ("Org_31", 2018, -16.0, True, "regulatory compliance lockout that stripped key society and governance disclosures"),
        ("Org_33", 2021, -15.0, True, "botched CMS migration causing severe mobile usability and navigation regressions"),
        ("Org_35", 2025, +18.5, True, "early adoption of machine-readable corporate content optimized for AI search assistants"),
        ("Org_37", 2020, -17.5, True, "supply-chain crisis communications breakdown with outdated customer guidance"),
        ("Org_39", 2023, +17.0, True, "acquisition of a digital-first subsidiary whose best practices were rolled out group-wide"),
        ("Org_41", 2024, -16.0, True, "divestment of consumer division leaving broken customer journeys across flagship domains"),
        # 5 UNEXPLAINED shocks (no event brief will exist for these!)
        ("Org_15", 2022, +19.0, False, None),
        ("Org_22", 2023, -18.0, False, None),
        ("Org_30", 2024, +17.5, False, None),
        ("Org_44", 2021, -16.5, False, None),
        ("Org_48", 2025, +18.0, False, None),
    ]
    shock_map = {(o, y): (val, exp, desc) for o, y, val, exp, desc in shock_specs}

    rows = []
    for org in orgs:
        org_id = org["org_id"]
        for y in org["active_years"]:
            shock_val = shock_map.get((org_id, y), (0.0, False, None))[0]
            noise = rng.normal(0, 2.2)
            overall = float(np.clip(org["base_score"] + true_cum_trend[y] + shock_val + noise, 60, 275))

            # Distribute overall score proportionally across the 8 Bowen Craggs areas
            row = {
                "org_id": org_id,
                "sector": org["sector"],
                "year": y,
                "overall": round(overall, 2),
                "true_shock": shock_val,
            }
            for metric, max_val in METRIC_MAX.items():
                weight = max_val / 280.0
                m_val = np.clip(overall * weight + rng.normal(0, 0.8), 2.0, max_val)
                row[metric] = round(float(m_val), 2)
            rows.append(row)

    panel_df = pd.DataFrame(rows)
    panel_df.to_csv(DATA_DIR / "panel_metrics.csv", index=False)

    # Save ground-truth trend table
    gt_df = pd.DataFrame([
        {"year": y, "true_annual_delta": true_annual_delta[y], "true_cum_trend": true_cum_trend[y]}
        for y in YEARS
    ])
    gt_df.to_csv(DATA_DIR / "ground_truth_trends.csv", index=False)

    # Build 60 event briefs (15 org shocks + 10 industry events + 35 routine distractors)
    briefs = []
    doc_id = 1

    for org_id, y, val, explained, desc in shock_specs:
        if explained:
            direction = "surge" if val > 0 else "sharp decline"
            briefs.append({
                "doc_id": f"DOC_{doc_id:03d}",
                "org_id": org_id,
                "year": y,
                "category": "org_shock",
                "title": f"{org_id} Corporate Digital Update ({y})",
                "text": f"In {y}, {org_id} experienced a {direction} in its corporate digital communications performance following a {desc}.",
            })
            doc_id += 1

    industry_events = [
        (2020, "Global pandemic shifts corporate websites toward crisis communications and remote stakeholder support."),
        (2021, "Post-pandemic digital acceleration drives widespread upgrades in investor webcasts and careers portals."),
        (2022, "New ESG and sustainability disclosure standards prompt companies to expand Serving Society sections."),
        (2023, "Index composition shifts as several top-ranked legacy corporations exit the benchmark while newer emerging-market firms join."),
        (2024, "Continued panel turnover in the benchmark lowers raw cross-sectional averages despite steady gains among continuing companies."),
        (2025, "AI search optimization ('serving humans and machines') becomes a top priority across corporate digital teams."),
        (2018, "GDPR rollout triggers widespread cookie-banner and privacy-policy updates across European corporate sites."),
        (2019, "Mobile-first indexing pushes organizations to simplify corporate navigation and page speed."),
        (2017, "Social media integration on corporate homepages matures across global blue-chip firms."),
        (2016, "Baseline year for the 10-year longitudinal corporate digital communications benchmark."),
    ]
    for y, text in industry_events:
        briefs.append({
            "doc_id": f"DOC_{doc_id:03d}",
            "org_id": "INDUSTRY",
            "year": y,
            "category": "industry_event",
            "title": f"Industry Benchmark Brief ({y})",
            "text": text,
        })
        doc_id += 1

    # 35 routine distractor briefs
    routine_templates = [
        "{org} published its routine quarterly earnings calendar in {year} with no major structural changes to its digital estate.",
        "{org} maintained steady editorial cadence on its corporate blog throughout {year}.",
        "{org} renewed its standard web hosting and accessibility compliance certificate in {year}.",
        "{org} hosted its annual general meeting online in {year} using its existing investor portal.",
    ]
    for i in range(35):
        o = f"Org_{(i % 40) + 10:02d}"
        y = YEARS[i % len(YEARS)]
        tmpl = routine_templates[i % len(routine_templates)]
        briefs.append({
            "doc_id": f"DOC_{doc_id:03d}",
            "org_id": o,
            "year": y,
            "category": "routine",
            "title": f"{o} Routine Notice ({y})",
            "text": tmpl.format(org=o, year=y),
        })
        doc_id += 1

    with open(DATA_DIR / "event_briefs.json", "w", encoding="utf-8") as f:
        json.dump(briefs, f, indent=2)

    # Save shock metadata for automated QA benchmark generation
    with open(DATA_DIR / "shocks_ground_truth.json", "w", encoding="utf-8") as f:
        json.dump([
            {"org_id": o, "year": y, "shock_val": val, "explained": exp, "cause": desc}
            for o, y, val, exp, desc in shock_specs
        ], f, indent=2)

    print(f"Saved {len(panel_df)} panel rows -> data/panel_metrics.csv")
    print(f"Saved {len(briefs)} event briefs -> data/event_briefs.json")
    print(f"Saved ground truth -> data/ground_truth_trends.csv & data/shocks_ground_truth.json")


if __name__ == "__main__":
    generate_panel()