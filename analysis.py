"""
Mental Health in Technology-related Jobs - unsupervised learning case study.
Course: DLBDSMLUSL01 - Machine Learning: Unsupervised Learning and Feature Engineering

Pipeline stages (matching the written case study):
  1. Exploratory data analysis          (Figures 1-3)
  2. Preprocessing                       (age outliers, gender standardization,
                                          missing-value handling, feature removal)
  3. Feature engineering                 (one-hot encoding + standardization)
  4. Feature association analysis        (Cramér's V, Spearman - Figures 4-5)
  5. Dimensionality reduction            (PCA ~90% variance, t-SNE - Figures 6-7)
  6. Clustering                          (K-Means + elbow/silhouette, Ward
                                          dendrogram, DBSCAN - Figures 8-11)
  7. Cluster profiling and robustness    (Figures 12-16; routing and scaling
                                          sensitivity checks)
  8. Core-workforce stage 2              (Figure 17)
  9. Workplace-climate segmentation      (employees clustered on the eleven
                                          employer-climate questions only;
                                          bootstrap stability - Figures 18-20)
 10. Summary outputs                     (analysis_summary.json + CSV tables)

Run:  python analysis.py            (expects the OSMI 2016 CSV in data/)
Outputs are written to figures/ and outputs/.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
import scipy.stats as ss
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
OUT_DIR = ROOT / "outputs"

# Questions whose answer categories form a clear ordinal scale (used for Spearman).
ORDINAL_SCALES = {
    "how_willing_would_you_be_to_share_with_friends_and_family_that_you_have_a_mental_illness": {
        "Not open at all": 1, "Somewhat not open": 2, "Neutral": 3,
        "Somewhat open": 4, "Very open": 5,
    },
    "if_a_mental_health_issue_prompted_you_to_request_a_medical_leave_from_work_asking_for_that_leave_would_be": {
        "Very easy": 1, "Somewhat easy": 2, "Neither easy nor difficult": 3,
        "Somewhat difficult": 4, "Very difficult": 5,
    },
    "if_you_have_a_mental_health_issue_do_you_feel_that_it_interferes_with_your_work_when_being_treated_effectively": {
        "Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3,
    },
    "if_you_have_a_mental_health_issue_do_you_feel_that_it_interferes_with_your_work_when_not_being_treated_effectively": {
        "Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3,
    },
    "how_many_employees_does_your_company_or_organization_have": {
        "1-5": 1, "6-25": 2, "26-100": 3, "100-500": 4, "500-1000": 5,
        "More than 1000": 6,
    },
}

SHORT_ORDINAL_LABELS = {
    "how_willing_would_you_be_to_share_with_friends_and_family_that_you_have_a_mental_illness": "willing to share",
    "if_a_mental_health_issue_prompted_you_to_request_a_medical_leave_from_work_asking_for_that_leave_would_be": "leave difficulty",
    "if_you_have_a_mental_health_issue_do_you_feel_that_it_interferes_with_your_work_when_being_treated_effectively": "interference (treated)",
    "if_you_have_a_mental_health_issue_do_you_feel_that_it_interferes_with_your_work_when_not_being_treated_effectively": "interference (untreated)",
    "how_many_employees_does_your_company_or_organization_have": "company size",
    "what_is_your_age": "age",
}


# Short human-readable labels for figures (keys are slugified question texts).
SHORT_LABELS = {
    "are_you_self_employed": "Self-employed",
    "how_many_employees_does_your_company_or_organization_have": "Company size",
    "is_your_employer_primarily_a_tech_company_organization": "Employer is a tech company",
    "does_your_employer_provide_mental_health_benefits_as_part_of_healthcare_coverage": "Employer provides MH benefits",
    "do_you_know_the_options_for_mental_health_care_available_under_your_employer_provided_coverage": "Knows care options (current coverage)",
    "has_your_employer_ever_formally_discussed_mental_health_for_example_as_part_of_a_wellness_campaign_or_other_official_communication": "Employer formally discussed MH",
    "does_your_employer_offer_resources_to_learn_more_about_mental_health_concerns_and_options_for_seeking_help": "Employer offers MH resources",
    "is_your_anonymity_protected_if_you_choose_to_take_advantage_of_mental_health_or_substance_abuse_treatment_resources_provided_by_your_employer": "Anonymity protected",
    "if_a_mental_health_issue_prompted_you_to_request_a_medical_leave_from_work_asking_for_that_leave_would_be": "Asking for MH leave would be",
    "do_you_think_that_discussing_a_mental_health_disorder_with_your_employer_would_have_negative_consequences": "Discussing MH with employer is risky",
    "do_you_think_that_discussing_a_physical_health_issue_with_your_employer_would_have_negative_consequences": "Discussing physical health is risky",
    "would_you_feel_comfortable_discussing_a_mental_health_disorder_with_your_coworkers": "Comfortable telling coworkers",
    "would_you_feel_comfortable_discussing_a_mental_health_disorder_with_your_direct_supervisor_s": "Comfortable telling supervisor",
    "do_you_feel_that_your_employer_takes_mental_health_as_seriously_as_physical_health": "Employer takes MH as seriously",
    "have_you_heard_of_or_observed_negative_consequences_for_co_workers_who_have_been_open_about_mental_health_issues_in_your_workplace": "Saw consequences for open coworkers",
    "do_you_have_previous_employers": "Has previous employers",
    "have_your_previous_employers_provided_mental_health_benefits": "Prev. employers: MH benefits",
    "were_you_aware_of_the_options_for_mental_health_care_provided_by_your_previous_employers": "Prev. employers: knew care options",
    "did_your_previous_employers_ever_formally_discuss_mental_health_as_part_of_a_wellness_campaign_or_other_official_communication": "Prev. employers: discussed MH",
    "did_your_previous_employers_provide_resources_to_learn_more_about_mental_health_issues_and_how_to_seek_help": "Prev. employers: MH resources",
    "was_your_anonymity_protected_if_you_chose_to_take_advantage_of_mental_health_or_substance_abuse_treatment_resources_with_previous_employers": "Prev. employers: anonymity protected",
    "do_you_think_that_discussing_a_mental_health_disorder_with_previous_employers_would_have_negative_consequences": "Prev. employers: discussing MH risky",
    "do_you_think_that_discussing_a_physical_health_issue_with_previous_employers_would_have_negative_consequences": "Prev. employers: physical health risky",
    "would_you_have_been_willing_to_discuss_a_mental_health_issue_with_your_previous_co_workers": "Prev. employers: tell coworkers",
    "would_you_have_been_willing_to_discuss_a_mental_health_issue_with_your_direct_supervisor_s": "Prev. employers: tell supervisor",
    "did_you_feel_that_your_previous_employers_took_mental_health_as_seriously_as_physical_health": "Prev. employers: MH taken seriously",
    "did_you_hear_of_or_observe_negative_consequences_for_co_workers_with_mental_health_issues_in_your_previous_workplaces": "Prev. employers: saw consequences",
    "would_you_be_willing_to_bring_up_a_physical_health_issue_with_a_potential_employer_in_an_interview": "Would raise physical issue in interview",
    "would_you_bring_up_a_mental_health_issue_with_a_potential_employer_in_an_interview": "Would raise MH issue in interview",
    "do_you_feel_that_being_identified_as_a_person_with_a_mental_health_issue_would_hurt_your_career": "Being identified would hurt career",
    "do_you_think_that_team_members_co_workers_would_view_you_more_negatively_if_they_knew_you_suffered_from_a_mental_health_issue": "Coworkers would view me negatively",
    "how_willing_would_you_be_to_share_with_friends_and_family_that_you_have_a_mental_illness": "Willing to tell friends/family",
    "have_you_observed_or_experienced_an_unsupportive_or_badly_handled_response_to_a_mental_health_issue_in_your_current_or_previous_workplace": "Saw badly handled MH response",
    "have_your_observations_of_how_another_individual_who_discussed_a_mental_health_disorder_made_you_less_likely_to_reveal_a_mental_health_issue_yourself_in_your_current_workplace": "Observations made me less likely to disclose",
    "do_you_have_a_family_history_of_mental_illness": "Family history of mental illness",
    "have_you_had_a_mental_health_disorder_in_the_past": "Had disorder in the past",
    "do_you_currently_have_a_mental_health_disorder": "Currently has a disorder",
    "have_you_been_diagnosed_with_a_mental_health_condition_by_a_medical_professional": "Diagnosed by a professional",
    "have_you_ever_sought_treatment_for_a_mental_health_issue_from_a_mental_health_professional": "Ever sought treatment",
    "if_you_have_a_mental_health_issue_do_you_feel_that_it_interferes_with_your_work_when_being_treated_effectively": "Interferes with work (treated)",
    "if_you_have_a_mental_health_issue_do_you_feel_that_it_interferes_with_your_work_when_not_being_treated_effectively": "Interferes with work (untreated)",
    "what_is_your_age": "Age",
    "what_is_your_gender": "Gender",
    "what_country_do_you_live_in": "Country of residence",
    "what_country_do_you_work_in": "Country of work",
    "do_you_work_remotely": "Works remotely",
}


def short_label(name: str, columns) -> str:
    """Readable 'question = answer' label for a one-hot column name."""
    for col in sorted(columns, key=len, reverse=True):
        if name.startswith(col + "_"):
            answer = name[len(col) + 1:]
            if answer in {"0", "0.0"}:
                answer = "No"
            elif answer in {"1", "1.0"}:
                answer = "Yes"
            question = SHORT_LABELS.get(col, col.replace("_", " ")[:45])
            return f"{question} = {answer}"
    return SHORT_LABELS.get(name, name)


def slug(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "_", str(text).strip().lower())
    return re.sub(r"_+", "_", text).strip("_")


def savefig(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=180)
    plt.close(fig)
    print(f"  wrote figures/{name}")


def normalize_gender(value: object):
    """Map the free-text gender field to Male / Female / Non-binary/Other.

    Rules are applied in order: explicit corrections for typos and phrasings,
    binary trans identities mapped to the stated gender, explicit non-binary
    markers, then generic female/male matching. Entries that none of the rules
    recognize are treated as missing rather than forced into a group.
    """
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    if text in {"", "nan", "unicorn", "none of your business", "human"}:
        return np.nan
    # Typos and free-text phrasings that clearly state a binary gender.
    if text in {"malr", "mail", "m|", "cisdude", "dude", "guy", "sex is male"} or text.startswith("i'm a man"):
        return "Male"
    # Binary trans identities: the stated gender, not a separate category.
    if any(m in text for m in ("mtf", "m2f", "male to female", "transgender woman", "trans woman")):
        return "Female"
    if any(m in text for m in ("ftm", "f2m", "female to male", "transgender man", "trans man")):
        return "Male"
    nonbinary_markers = (
        "non-binary", "nonbinary", "nb", "enby", "genderqueer", "gender queer",
        "genderfluid", "fluid", "androgynous", "agender", "bigender", "queer",
        "other", "male 9:1 female", "unsure", "genderflux", "transitioned",
    )
    if any(marker in text for marker in nonbinary_markers):
        return "Non-binary/Other"
    # AFAB/AMAB alone state sex assigned at birth, not gender identity. A
    # stated gender alongside them ("AFAB woman") is caught by the female/male
    # rules below; a bare AFAB/AMAB is treated as missing.
    if text in {"afab", "amab"}:
        return np.nan
    # Word-aware matching: "woman" is checked before "man" (substring), and
    # \b boundaries let phrases like "AMAB man" resolve to the stated gender.
    if text in {"fem", "f"} or text.startswith("cis f") or re.search(r"\b(female|woman)\b", text):
        return "Female"
    if text in {"m"} or text.startswith("cis m") or re.search(r"\b(male|man)\b", text):
        return "Male"
    # Unrecognized free text: missing, not silently "Non-binary/Other".
    return np.nan


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Bias-corrected Cramér's V (Bergsma, 2013) between two categorical series."""
    confusion = pd.crosstab(x, y)
    if confusion.shape[0] < 2 or confusion.shape[1] < 2:
        return float("nan")
    chi2 = ss.chi2_contingency(confusion, correction=False).statistic
    n = float(confusion.to_numpy().sum())
    if n <= 1:
        return float("nan")
    phi2 = chi2 / n
    r, k = confusion.shape
    phi2corr = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rcorr = r - (r - 1) ** 2 / (n - 1)
    kcorr = k - (k - 1) ** 2 / (n - 1)
    denom = min(kcorr - 1, rcorr - 1)
    if denom <= 0:
        return float("nan")
    return float(np.sqrt(phi2corr / denom))


# --------------------------------------------------------------------------
# Stage 3: workplace-climate segmentation
# --------------------------------------------------------------------------
# The eleven questions describing how respondents experience their CURRENT
# employer's handling of mental health. Health-status questions are not
# inputs; they are only compared across the resulting segments, in aggregate.
CLIMATE_ITEMS = [
    "does_your_employer_provide_mental_health_benefits_as_part_of_healthcare_coverage",
    "do_you_know_the_options_for_mental_health_care_available_under_your_employer_provided_coverage",
    "has_your_employer_ever_formally_discussed_mental_health_for_example_as_part_of_a_wellness_campaign_or_other_official_communication",
    "does_your_employer_offer_resources_to_learn_more_about_mental_health_concerns_and_options_for_seeking_help",
    "is_your_anonymity_protected_if_you_choose_to_take_advantage_of_mental_health_or_substance_abuse_treatment_resources_provided_by_your_employer",
    "if_a_mental_health_issue_prompted_you_to_request_a_medical_leave_from_work_asking_for_that_leave_would_be",
    "do_you_think_that_discussing_a_mental_health_disorder_with_your_employer_would_have_negative_consequences",
    "would_you_feel_comfortable_discussing_a_mental_health_disorder_with_your_coworkers",
    "would_you_feel_comfortable_discussing_a_mental_health_disorder_with_your_direct_supervisor_s",
    "do_you_feel_that_your_employer_takes_mental_health_as_seriously_as_physical_health",
    "have_you_heard_of_or_observed_negative_consequences_for_co_workers_who_have_been_open_about_mental_health_issues_in_your_workplace",
]
# Answers that describe a supportive climate, per item. "I don't know",
# "I am not sure", "Maybe" and "Neither easy nor difficult" count as
# uncertain; "Not eligible ..." and "No answer" as not applicable; the rest
# as unfavorable.
FAVORABLE = {
    CLIMATE_ITEMS[0]: {"Yes"}, CLIMATE_ITEMS[1]: {"Yes"}, CLIMATE_ITEMS[2]: {"Yes"},
    CLIMATE_ITEMS[3]: {"Yes"}, CLIMATE_ITEMS[4]: {"Yes"},
    CLIMATE_ITEMS[5]: {"Very easy", "Somewhat easy"}, CLIMATE_ITEMS[6]: {"No"},
    CLIMATE_ITEMS[7]: {"Yes"}, CLIMATE_ITEMS[8]: {"Yes"}, CLIMATE_ITEMS[9]: {"Yes"},
    CLIMATE_ITEMS[10]: {"No"},
}
UNCERTAIN = {"I don't know", "I am not sure", "Maybe", "Neither easy nor difficult"}
NOT_APPLICABLE = {"Not eligible for coverage / N/A", "No answer", "Not applicable"}
SEGMENT_COLORS = {"Supported": "#55a868", "Uncertain": "#d9a441", "Unsupported": "#c44e52"}
STABLE_JACCARD = 0.85  # Hennig (2007): mean Jaccard >= 0.85 = highly stable cluster


def answer_valence(item: str, answer: str) -> str:
    if answer in NOT_APPLICABLE:
        return "not applicable"
    if answer in FAVORABLE[item]:
        return "favorable"
    if answer in UNCERTAIN:
        return "uncertain"
    return "unfavorable"


def bootstrap_jaccard(X: np.ndarray, labels: np.ndarray, k: int, n_boot: int, seed: int) -> np.ndarray:
    """Cluster-wise stability (Hennig, 2007): mean best-match Jaccard per cluster.

    Each bootstrap sample is re-clustered; every original cluster, restricted
    to the points drawn, is compared with its best-matching new cluster.
    """
    rng = np.random.default_rng(seed)
    scores = np.zeros((n_boot, k))
    for b in range(n_boot):
        idx = rng.choice(len(X), size=len(X), replace=True)
        km = KMeans(n_clusters=k, random_state=seed + b, n_init=10).fit(X[idx])
        drawn = np.unique(idx)
        new = km.predict(X[drawn])
        old = labels[drawn]
        for c in range(k):
            in_c = old == c
            if not in_c.any():
                continue
            scores[b, c] = max(
                np.sum(in_c & (new == d)) / np.sum(in_c | (new == d)) for d in range(k))
    return scores.mean(axis=0)


def climate_segmentation(clean_df: pd.DataFrame, role_flags: pd.DataFrame, summary: dict) -> pd.Series:
    """Cluster employed respondents on the employer-climate items only."""
    emp_mask = clean_df["are_you_self_employed"].astype(str).isin(["0", "0.0"])
    climate = clean_df.loc[emp_mask, CLIMATE_ITEMS].astype(str)
    # Plain (unscaled) one-hot: the squared Euclidean distance between two
    # respondents is twice the number of questions they answered differently
    # (the simple-matching dissimilarity of k-modes, Huang 1998), so every
    # question carries equal weight however rare an answer is.
    Xc_df = pd.get_dummies(climate, prefix=CLIMATE_ITEMS, dtype=float)
    Xc = Xc_df.to_numpy()

    rows, labels_by_k, jaccard_by_k = [], {}, {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20).fit(Xc)
        labels_by_k[k] = km.labels_
        jac = jaccard_by_k[k] = bootstrap_jaccard(Xc, km.labels_, k, n_boot=50, seed=RANDOM_STATE)
        ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xc)
        rows.append({
            "k": k, "inertia": float(km.inertia_),
            "silhouette_score": float(silhouette_score(Xc, km.labels_, random_state=RANDOM_STATE)),
            "min_bootstrap_jaccard": float(jac.min()), "mean_bootstrap_jaccard": float(jac.mean()),
            "ward_ari": float(adjusted_rand_score(km.labels_, ward)),
        })
    sel = pd.DataFrame(rows)
    sel.to_csv(OUT_DIR / "climate_model_selection.csv", index=False)
    # Selection rule, fixed before looking at the profiles: the finest
    # partition in which EVERY segment is highly stable under resampling.
    stable = sel[sel["min_bootstrap_jaccard"] >= STABLE_JACCARD]
    k_sel = int(stable["k"].max()) if len(stable) else int(sel.loc[sel["silhouette_score"].idxmax(), "k"])
    raw = labels_by_k[k_sel]

    # Name segments from their answers: highest favorable share -> Supported,
    # highest uncertain share among the rest -> Uncertain, last -> Unsupported.
    valence = pd.DataFrame({c: [answer_valence(c, a) for a in climate[c]] for c in CLIMATE_ITEMS},
                           index=climate.index)
    shares = pd.DataFrame({
        v: (valence == v).mean(axis=1).groupby(raw).mean()
        for v in ["favorable", "uncertain", "unfavorable", "not applicable"]})
    if k_sel == 3:
        order = [int(shares["favorable"].idxmax())]
        rest = shares.drop(index=order)
        order.append(int(rest["uncertain"].idxmax()))
        order.append(int(rest.drop(index=order[1]).index[0]))
        names = dict(zip(order, ["Supported", "Uncertain", "Unsupported"]))
    else:
        names = {c: f"Segment {chr(65 + i)}" for i, c in enumerate(
            shares["favorable"].sort_values(ascending=False).index)}
    seg = pd.Series(raw, index=climate.index).map(names)
    seg_order = [names[c] for c in sorted(names, key=lambda c: -shares.loc[c, "favorable"])]
    shares.index = [names[c] for c in shares.index]
    shares = shares.loc[seg_order]
    colors = [SEGMENT_COLORS.get(s, "#4c72b0") for s in seg_order]
    print(f"Climate segmentation: n={len(climate)}, k={k_sel}, sizes={seg.value_counts().to_dict()}")

    # ---- profile table: share of each answer per segment
    profile_rows = []
    for item in CLIMATE_ITEMS:
        tab = pd.crosstab(climate[item], seg, normalize="columns")
        for answer in tab.index:
            row = {"item": SHORT_LABELS.get(item, item), "answer": answer,
                   "valence": answer_valence(item, answer)}
            row.update({s: float(tab.loc[answer, s]) for s in seg_order})
            profile_rows.append(row)
    pd.DataFrame(profile_rows).to_csv(OUT_DIR / "climate_segment_profiles.csv", index=False)

    # ---- Figure 19: climate profile per segment (Likert-style stacked bars)
    val_colors = {"favorable": "#55a868", "uncertain": "#bdbdbd",
                  "unfavorable": "#c44e52", "not applicable": "#e8e8e8"}
    fig, axes = plt.subplots(1, len(seg_order), figsize=(10.5, 6.6), sharey=True)
    for ax, s in zip(np.atleast_1d(axes), seg_order):
        part = valence[seg == s]
        left = np.zeros(len(CLIMATE_ITEMS))
        for v, col in val_colors.items():
            vals = np.array([(part[c] == v).mean() for c in CLIMATE_ITEMS])
            ax.barh(range(len(CLIMATE_ITEMS)), vals, left=left, color=col,
                    edgecolor="white", linewidth=0.5, label=v)
            for i, (l, w) in enumerate(zip(left, vals)):
                if w >= 0.14 and v != "not applicable":
                    ax.text(l + w / 2, i, f"{w:.0%}", ha="center", va="center", fontsize=9,
                            color="white" if v != "uncertain" else "black")
            left += vals
        ax.set_xlim(0, 1)
        ax.set_title(f"{s} (n={int((seg == s).sum())}, {(seg == s).mean():.0%})", fontsize=12,
                     color=SEGMENT_COLORS.get(s, "black"), fontweight="bold")
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0%", "50%", "100%"], fontsize=10)
    np.atleast_1d(axes)[0].set_yticks(range(len(CLIMATE_ITEMS)))
    np.atleast_1d(axes)[0].set_yticklabels([SHORT_LABELS.get(c, c) for c in CLIMATE_ITEMS], fontsize=11)
    np.atleast_1d(axes)[0].invert_yaxis()
    handles, lab_txt = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, lab_txt, loc="lower center", ncol=4, fontsize=11, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG_DIR / "figure_19_climate_segment_profiles.png", dpi=180)
    plt.close(fig)
    print("  wrote figures/figure_19_climate_segment_profiles.png")

    # ---- context: characteristics that were NOT clustering inputs
    ctx_df = clean_df.loc[emp_mask]
    ctx = {
        "Being identified would hurt career": ctx_df[
            "do_you_feel_that_being_identified_as_a_person_with_a_mental_health_issue_would_hurt_your_career"
        ].astype(str).str.startswith("Yes"),
        "Coworkers would view me negatively": ctx_df[
            "do_you_think_that_team_members_co_workers_would_view_you_more_negatively_if_they_knew_you_suffered_from_a_mental_health_issue"
        ].astype(str).str.startswith("Yes"),
        "Saw badly handled MH response": ctx_df[
            "have_you_observed_or_experienced_an_unsupportive_or_badly_handled_response_to_a_mental_health_issue_in_your_current_or_previous_workplace"
        ].astype(str).str.startswith("Yes"),
        "Open with friends/family": ctx_df[
            "how_willing_would_you_be_to_share_with_friends_and_family_that_you_have_a_mental_illness"
        ].isin(["Somewhat open", "Very open"]),
        "Manages people (team lead/executive)": role_flags.loc[emp_mask, "Manages people"],
        "Company with >1000 employees": ctx_df[
            "how_many_employees_does_your_company_or_organization_have"].astype(str) == "More than 1000",
        "Never works remotely": ctx_df["do_you_work_remotely"].astype(str) == "Never",
        "Diagnosed by a professional": ctx_df[
            "have_you_been_diagnosed_with_a_mental_health_condition_by_a_medical_professional"
        ].astype(str) == "Yes",
        "Currently has a disorder": ctx_df["do_you_currently_have_a_mental_health_disorder"].astype(str) == "Yes",
    }
    ctx_table = pd.DataFrame({name: s.groupby(seg).mean() for name, s in ctx.items()}).T[seg_order]
    ctx_table["all_employees"] = [float(s.mean()) for s in ctx.values()]
    # association of segment membership with each non-input characteristic
    ctx_table["cramers_v_with_segment"] = [cramers_v(seg, s.astype(str)) for s in ctx.values()]
    ctx_table.to_csv(OUT_DIR / "climate_segment_context.csv")

    # ---- Figure 20: context characteristics by segment
    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    y = np.arange(len(ctx_table))
    h = 0.8 / len(seg_order)
    for i, (s, col) in enumerate(zip(seg_order, colors)):
        vals = ctx_table[s].to_numpy()
        ax.barh(y + i * h, vals, h, color=col, label=s)
        for yy, v in zip(y + i * h, vals):
            ax.text(v + 0.005, yy, f"{v:.0%}", va="center", fontsize=9)
    ax.set_yticks(y + h * (len(seg_order) - 1) / 2)
    ax.set_yticklabels([f"{n}  (V = {v:.2f})" for n, v in
                        zip(ctx_table.index, ctx_table["cramers_v_with_segment"])], fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, max(1.0, float(ctx_table[seg_order].to_numpy().max()) + 0.08))
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Share of respondents in segment")
    ax.set_title("Climate segments compared on characteristics that were NOT clustering inputs\n"
                 "(V = bias-corrected Cramér's V between segment and characteristic)", fontsize=12)
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(axis="x", alpha=0.25)
    savefig(fig, "figure_20_climate_segment_context.png")

    # ---- Figure 18: model selection + 2D view of the climate space
    pca2 = PCA(n_components=2, random_state=RANDOM_STATE).fit(Xc)
    P = pca2.transform(Xc)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].plot(sel["k"], sel["silhouette_score"], marker="o", color="#4c72b0")
    axes[0].set_title("Silhouette score")
    axes[1].plot(sel["k"], sel["min_bootstrap_jaccard"], marker="o", color="#c44e52",
                 label="least stable segment")
    axes[1].plot(sel["k"], sel["mean_bootstrap_jaccard"], marker=".", color="gray",
                 linestyle="--", label="mean over segments")
    axes[1].axhline(STABLE_JACCARD, color="black", linestyle=":", linewidth=1,
                    label=f"highly stable ({STABLE_JACCARD})")
    axes[1].set_title("Bootstrap stability (Jaccard, 50 resamples)")
    axes[1].legend(fontsize=8)
    for ax in axes[:2]:
        ax.axvline(k_sel, color="gray", linestyle="--", linewidth=1)
        ax.set_xlabel("Number of segments (k)")
        ax.grid(alpha=0.25)
    for s, col in zip(seg_order, colors):
        m = (seg == s).to_numpy()
        axes[2].scatter(P[m, 0], P[m, 1], s=10, alpha=0.55, color=col, label=s)
    axes[2].set_xlabel(f"PC1 ({pca2.explained_variance_ratio_[0]:.0%} variance)")
    axes[2].set_ylabel(f"PC2 ({pca2.explained_variance_ratio_[1]:.0%} variance)")
    axes[2].set_title("Climate space, first two principal components")
    axes[2].legend(fontsize=8)
    savefig(fig, "figure_18_climate_model_selection.png")

    sel_row = sel[sel["k"] == k_sel].iloc[0]
    jac_sel = jaccard_by_k[k_sel]
    summary["climate_segmentation"] = {
        "respondents": int(emp_mask.sum()),
        "items": len(CLIMATE_ITEMS),
        "encoded_columns": int(Xc.shape[1]),
        "selection_rule": f"largest k with every segment's mean bootstrap Jaccard >= {STABLE_JACCARD}",
        "selected_k": k_sel,
        "model_selection": sel.round(4).to_dict(orient="records"),
        "silhouette_selected": float(sel_row["silhouette_score"]),
        "ward_ari_selected": float(sel_row["ward_ari"]),
        "segment_sizes": {s: int((seg == s).sum()) for s in seg_order},
        "segment_shares": {s: float((seg == s).mean()) for s in seg_order},
        "bootstrap_jaccard_by_segment": {names[c]: float(jac_sel[c]) for c in range(k_sel)},
        "answer_valence_shares": shares.round(4).to_dict(orient="index"),
        "pca_2d_explained_variance": float(pca2.explained_variance_ratio_.sum()),
        "context": ctx_table.round(4).to_dict(orient="index"),
    }
    out = pd.Series(np.nan, index=clean_df.index, dtype=object)
    out.loc[seg.index] = seg
    return out


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)
    summary: dict = {}

    # ------------------------------------------------------------------ load
    candidates = sorted(DATA_DIR.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError("Place the OSMI 2016 CSV in the data/ folder.")
    csv_path = candidates[0]
    df = pd.read_csv(csv_path)
    df.columns = [slug(c) for c in df.columns]
    df = df.replace(r"^\s*$", np.nan, regex=True)
    summary["source_csv"] = csv_path.name
    summary["raw_rows"] = int(df.shape[0])
    summary["raw_columns"] = int(df.shape[1])
    print(f"Loaded {csv_path.name}: {df.shape[0]} rows x {df.shape[1]} columns")

    # ------------------------------------------------- 1. EDA: missing values
    missing = df.isna().mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8.5, 11))
    ax.barh(range(len(missing)), missing.to_numpy()[::-1], color="#4c72b0")
    ax.set_yticks(range(len(missing)))
    ax.set_yticklabels([c[:58] for c in missing.index[::-1]], fontsize=4.5)
    ax.axvline(0.5, color="red", linestyle="--", linewidth=1, label="50% removal threshold")
    ax.set_xlabel("Share of missing values")
    ax.set_title("Missing values by feature (OSMI 2016)")
    ax.legend(loc="lower right", fontsize=8)
    savefig(fig, "figure_01_missing_values.png")

    # -------------------------------------------- 2. preprocessing: age rows
    age_col = "what_is_your_age"
    age = pd.to_numeric(df[age_col], errors="coerce")
    bad_age = (age < 18) | (age > 75)
    summary["age_outlier_rows_removed"] = int(bad_age.sum())
    summary["age_outlier_values"] = sorted(age[bad_age].dropna().astype(int).tolist())
    df = df[~bad_age].reset_index(drop=True)
    df[age_col] = pd.to_numeric(df[age_col], errors="coerce")
    print(f"Removed {summary['age_outlier_rows_removed']} age-outlier rows -> {len(df)} rows")

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.hist(df[age_col].dropna(), bins=30, color="#4c72b0", edgecolor="white")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Respondents")
    ax.set_title("Age distribution of survey respondents (after outlier removal)")
    ax.grid(alpha=0.25)
    savefig(fig, "figure_02_age_distribution.png")

    # ------------------------------------------------ gender standardization
    gender_col = "what_is_your_gender"
    summary["gender_unique_raw"] = int(df[gender_col].nunique(dropna=True))
    raw_map = pd.DataFrame({
        "raw_value": df[gender_col],
        "normalized": df[gender_col].map(normalize_gender),
    }).value_counts(dropna=False).rename("count").reset_index()
    raw_map.to_csv(OUT_DIR / "gender_normalization_map.csv", index=False)
    df[gender_col] = df[gender_col].map(normalize_gender)
    summary["gender_unique_after"] = int(df[gender_col].nunique(dropna=True))

    counts = df[gender_col].value_counts()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars = ax.bar(counts.index, counts.to_numpy(), color=["#4c72b0", "#dd8452", "#55a868"])
    for bar, value in zip(bars, counts.to_numpy()):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 8, f"{value}", ha="center", fontsize=9)
    ax.set_ylabel("Respondents")
    ax.set_title(f"Gender distribution after standardization ({summary['gender_unique_raw']} raw entries → 3 groups)")
    savefig(fig, "figure_03_gender_distribution.png")

    # ------------------------------ work position: multi-select -> role flags
    # The work-position answer is a "|"-separated multi-select (264 distinct
    # combinations), which looks like high-cardinality free text but is built
    # from a small fixed list of roles. Decomposing it into one indicator per
    # role recovers that information; the flags are used to profile segments.
    position_col = "which_of_the_following_best_describes_your_work_position"
    position_lists = df[position_col].fillna("").astype(str).map(
        lambda v: [p.strip() for p in v.split("|") if p.strip()])
    role_names = sorted({r for roles in position_lists for r in roles})
    role_flags = pd.DataFrame(
        {r: position_lists.map(lambda roles, r=r: r in roles) for r in role_names}, index=df.index)
    role_flags["Manages people"] = role_flags.get("Supervisor/Team Lead", False) | role_flags.get(
        "Executive Leadership", False)
    summary["work_position_combinations"] = int(df[position_col].nunique(dropna=True))
    summary["work_position_roles"] = len(role_names)

    # ------------------------------------- missing-value + feature removal
    n = len(df)
    dropped = {}
    keep_cols = []
    for col in df.columns:
        s = df[col]
        miss = float(s.isna().mean())
        unique = int(s.nunique(dropna=True))
        non_null = s.dropna().astype(str)
        avg_len = float(non_null.str.len().mean()) if len(non_null) else 0.0
        if unique <= 1:
            dropped[col] = "constant or empty"
        elif miss > 0.50:
            dropped[col] = "more than 50% missing"
        elif "us_state_or_territory" in col:
            # Only asked of US respondents; imputing a state for the ~41%
            # non-US respondents would fabricate data, and the country
            # columns already carry the geographic signal.
            dropped[col] = "US-only question; geography covered by country columns"
        elif col == position_col:
            dropped[col] = f"multi-select; decomposed into {len(role_names)} role indicators (profiling)"
        elif unique > 60 and avg_len > 25:
            dropped[col] = "high-cardinality free text"
        elif col in {"why_or_why_not", "why_or_why_not_1"}:
            dropped[col] = "open-ended free text"
        else:
            keep_cols.append(col)
    pd.DataFrame(
        [{"feature": c, "reason": r} for c, r in dropped.items()]
    ).to_csv(OUT_DIR / "removed_features.csv", index=False)
    df = df[keep_cols]
    summary["features_removed"] = len(dropped)
    summary["features_retained"] = len(keep_cols)
    print(f"Removed {len(dropped)} features -> {len(keep_cols)} retained")

    # ------------------------------------------------------------ imputation
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 5]
    categorical_cols = [c for c in df.columns if c not in numeric_cols]
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())
    # Survey missingness is mostly structural: the questionnaire's branching
    # rules let self-employed respondents skip the employer block and
    # respondents without previous employers skip the previous-employer block.
    # ASSUMPTION (the formal routing specification is not distributed with the
    # dataset): a column is treated as gated when at least 90% of an
    # ineligible subgroup left it blank. Cells matching a detected gate are
    # INFERRED skips and become an explicit "Not applicable". Remaining
    # genuine non-response is mode-imputed when sporadic (<=5%), or kept as an
    # explicit "No answer" category when a column's residual missingness
    # exceeds 5% (e.g. coverage questions that depend on the benefits answer).
    se_mask = pd.to_numeric(df["are_you_self_employed"], errors="coerce") == 1
    noprev_mask = pd.to_numeric(df["do_you_have_previous_employers"], errors="coerce") == 0
    imputation_log = []
    for col in categorical_cols:
        df[col] = df[col].where(df[col].isna(), df[col].astype(str))
        miss = df[col].isna()
        if not miss.any():
            continue
        gated = pd.Series(False, index=df.index)
        gates = []
        for gate_name, gate_mask in (("self-employed", se_mask), ("no previous employers", noprev_mask)):
            # a column belongs to a gated block when (nearly) every ineligible
            # respondent left it blank
            if gate_mask.any() and miss[gate_mask].mean() >= 0.90:
                gated |= miss & gate_mask
                gates.append(gate_name)
        residual = miss & ~gated
        if gated.any():
            df.loc[gated, col] = "Not applicable"
        residual_action = ""
        if residual.any():
            if residual.mean() > 0.05:
                # Unexplained missingness is NOT asserted to be a designed
                # skip: it keeps its own explicit non-response category.
                df.loc[residual, col] = "No answer"
                residual_action = "kept as explicit No answer"
            else:
                mode = df[col].mode(dropna=True)
                df.loc[residual, col] = mode.iloc[0] if len(mode) else "No answer"
                residual_action = "mode-imputed"
        imputation_log.append({
            "feature": col, "gates": ", ".join(gates) or "none",
            "inferred_skips": int(gated.sum()),
            "residual_missing": int(residual.sum()),
            "residual_action": residual_action,
        })
    pd.DataFrame(imputation_log).to_csv(OUT_DIR / "imputation_decisions.csv", index=False)
    summary["imputation_gated_cells"] = int(sum(r["inferred_skips"] for r in imputation_log))
    summary["imputation_residual_cells"] = int(sum(r["residual_missing"] for r in imputation_log))

    clean_df = df.copy()  # cleaned, imputed, pre-encoding - used for profiling

    # -------------------------------------------- 3. feature engineering
    # Every categorical feature is one-hot encoded: label encoding would
    # impose an arbitrary numeric ordering on nominal values (e.g. countries)
    # that distance-based methods would then treat as a real scale. To keep
    # the dimensionality manageable, rare categories (<1% of respondents) of
    # high-cardinality features such as country are grouped into "Other".
    onehot_cols = list(categorical_cols)
    rare_lumped = {}
    for col in onehot_cols:
        if df[col].nunique() > 12:
            freq = df[col].value_counts(normalize=True)
            rare = freq[freq < 0.01].index
            if len(rare):
                df[col] = df[col].where(~df[col].isin(rare), "Other")
                rare_lumped[col] = int(len(rare))
    encoded_parts = [df[numeric_cols].astype(float)] if numeric_cols else []
    if onehot_cols:
        encoded_parts.append(pd.get_dummies(df[onehot_cols], prefix=onehot_cols, dtype=float))
    X_df = pd.concat(encoded_parts, axis=1)
    X = StandardScaler().fit_transform(X_df.to_numpy())
    summary["encoded_feature_count"] = int(X.shape[1])
    summary["one_hot_features"] = len(onehot_cols)
    summary["rare_categories_grouped"] = rare_lumped
    print(f"Encoded matrix: {X.shape[0]} x {X.shape[1]}")

    X_out = pd.DataFrame(X, columns=X_df.columns)
    X_out.to_csv(OUT_DIR / "processed_data.csv", index=False)

    # -------------------------------- 4. association analysis: Cramér's V
    interp = [c for c in categorical_cols if 2 <= clean_df[c].nunique() <= 12]
    legend = pd.DataFrame({
        "code": [f"f{i + 1:02d}" for i in range(len(interp))],
        "feature": interp,
        "unique_values": [int(clean_df[c].nunique()) for c in interp],
    })
    legend.to_csv(OUT_DIR / "feature_association_legend.csv", index=False)

    matrix = pd.DataFrame(np.eye(len(interp)), index=interp, columns=interp)
    pairs = []
    for i in range(len(interp)):
        for j in range(i + 1, len(interp)):
            v = cramers_v(clean_df[interp[i]], clean_df[interp[j]])
            v = 0.0 if np.isnan(v) else v
            matrix.iloc[i, j] = matrix.iloc[j, i] = v
            pairs.append({"feature_a": interp[i], "feature_b": interp[j], "cramers_v": v})
    matrix.to_csv(OUT_DIR / "feature_association_cramers_v.csv")
    # Many pairs tie exactly (skip-logic blocks); break ties by name so the
    # ranking does not depend on floating-point noise across machines.
    pair_df = pd.DataFrame(pairs)
    pair_df = pair_df.assign(_v=pair_df["cramers_v"].round(10)).sort_values(
        ["_v", "feature_a", "feature_b"], ascending=[False, True, True]).drop(columns="_v").reset_index(drop=True)
    pair_df.to_csv(OUT_DIR / "feature_association_top_pairs.csv", index=False)
    summary["cramers_v_top_pairs"] = pair_df.head(5).to_dict(orient="records")
    summary["cramers_v_pairs_above_0_5"] = int((pair_df["cramers_v"] >= 0.5).sum())

    codes = legend["code"].tolist()
    fig, ax = plt.subplots(figsize=(11.5, 9.5))
    im = ax.imshow(matrix.to_numpy(), vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(codes)))
    ax.set_xticklabels(codes, rotation=90, fontsize=6)
    ax.set_yticks(range(len(codes)))
    ax.set_yticklabels(codes, fontsize=6)
    ax.set_title("Cramér's V association between categorical survey questions\n(codes mapped in outputs/feature_association_legend.csv)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Cramér's V (0 = independent, 1 = perfect association)")
    savefig(fig, "figure_04_cramers_v_heatmap.png")

    # ------------------------------------- Spearman for ordinal items + age
    ordinal_encoded = {
        SHORT_ORDINAL_LABELS[c]: clean_df[c].map(scale)
        for c, scale in ORDINAL_SCALES.items() if c in clean_df.columns
    }
    ordinal_encoded["age"] = clean_df[age_col]
    ord_df = pd.DataFrame(ordinal_encoded)
    rho = ord_df.corr(method="spearman")
    rho.to_csv(OUT_DIR / "feature_association_spearman_ordinal.csv")
    rabs = rho.abs().to_numpy().copy()
    np.fill_diagonal(rabs, 0.0)
    ii, jj = np.unravel_index(int(np.argmax(rabs)), rabs.shape)
    summary["spearman_strongest_pair"] = [str(rho.columns[ii]), str(rho.columns[jj])]
    summary["spearman_strongest_rho"] = float(rho.iloc[ii, jj])

    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    im = ax.imshow(rho.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(rho.columns)))
    ax.set_xticklabels(rho.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(rho.columns)))
    ax.set_yticklabels(rho.columns, fontsize=8)
    for i in range(rho.shape[0]):
        for j in range(rho.shape[1]):
            val = rho.iloc[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(val) >= 0.6 else "black")
    ax.set_title("Spearman rank correlation: ordinal survey items and age")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Spearman ρ")
    savefig(fig, "figure_05_spearman_ordinal_heatmap.png")

    # --------------------------------------------------- 5. PCA (90% variance)
    pca_full = PCA(random_state=RANDOM_STATE).fit(X)
    cumulative = np.cumsum(pca_full.explained_variance_ratio_)
    n_components_90 = int(np.searchsorted(cumulative, 0.90) + 1)
    pca = PCA(n_components=n_components_90, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X)
    summary["pca_components_for_90pct"] = n_components_90
    summary["pca_pc1_pc2_explained_variance"] = float(np.sum(pca.explained_variance_ratio_[:2]))
    pd.DataFrame({
        "component": [f"PC{i + 1}" for i in range(len(pca_full.explained_variance_ratio_))],
        "explained_variance_ratio": pca_full.explained_variance_ratio_,
        "cumulative_explained_variance": cumulative,
    }).to_csv(OUT_DIR / "pca_explained_variance.csv", index=False)
    print(f"PCA: {n_components_90} components retain 90% of variance")

    shown = min(60, len(cumulative))
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.bar(range(1, shown + 1), pca_full.explained_variance_ratio_[:shown],
           color="#4c72b0", label="Individual component")
    ax2 = ax.twinx()
    ax2.plot(range(1, shown + 1), cumulative[:shown], color="#c44e52", marker=".",
             markersize=3, label="Cumulative")
    ax2.axhline(0.90, color="gray", linestyle="--", linewidth=1)
    ax2.axvline(n_components_90, color="gray", linestyle=":", linewidth=1)
    ax2.annotate(f"90% at {n_components_90} components", xy=(n_components_90, 0.90),
                 xytext=(n_components_90 + 3, 0.78), fontsize=8,
                 arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance ratio")
    ax2.set_ylabel("Cumulative explained variance")
    ax2.set_ylim(0, 1.02)
    ax.set_title("PCA explained variance and cumulative variance")
    savefig(fig, "figure_06_pca_explained_variance.png")

    # --------------------------------------------------------------- t-SNE
    tsne = TSNE(n_components=2, perplexity=30, learning_rate=200,
                init="pca", random_state=RANDOM_STATE)
    X_tsne = tsne.fit_transform(X_pca)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.scatter(X_tsne[:, 0], X_tsne[:, 1], s=14, alpha=0.6, color="#4c72b0")
    ax.set_xlabel("t-SNE dimension 1")
    ax.set_ylabel("t-SNE dimension 2")
    ax.set_title("t-SNE 2D projection of the encoded survey space (perplexity = 30)")
    ax.grid(alpha=0.2)
    savefig(fig, "figure_07_tsne_uncolored.png")

    # ------------------------------------------- 6. K-Means model selection
    ks = range(2, 11)
    scores = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        lab = km.fit_predict(X_pca)
        scores.append({
            "k": k,
            "inertia": float(km.inertia_),
            "silhouette_score": float(silhouette_score(X_pca, lab, random_state=RANDOM_STATE)),
        })
    score_df = pd.DataFrame(scores)
    score_df.to_csv(OUT_DIR / "kmeans_model_selection.csv", index=False)
    best_k = int(score_df.sort_values(["silhouette_score", "k"], ascending=[False, True]).iloc[0]["k"])
    best_sil = float(score_df.loc[score_df["k"] == best_k, "silhouette_score"].iloc[0])
    summary["best_k_by_silhouette"] = best_k
    summary["best_silhouette_score"] = best_sil
    print(f"K-Means model selection: best k = {best_k} (silhouette {best_sil:.3f})")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(score_df["k"], score_df["inertia"], marker="o", color="#4c72b0")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].set_title("Elbow method")
    axes[0].grid(alpha=0.25)
    axes[1].plot(score_df["k"], score_df["silhouette_score"], marker="o", color="#c44e52")
    axes[1].axvline(best_k, color="gray", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Silhouette score")
    axes[1].set_title(f"Silhouette analysis (best k = {best_k})")
    axes[1].grid(alpha=0.25)
    savefig(fig, "figure_08_elbow_silhouette.png")

    kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=20)
    labels = kmeans.fit_predict(X_pca)

    # ------------------------------------------------ per-cluster silhouette
    sample_sil = silhouette_samples(X_pca, labels)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    y_lower = 10
    cmap = plt.get_cmap("tab10")
    for cluster in range(best_k):
        vals = np.sort(sample_sil[labels == cluster])
        ax.fill_betweenx(np.arange(y_lower, y_lower + len(vals)), 0, vals,
                         facecolor=cmap(cluster), alpha=0.8)
        ax.text(-0.02, y_lower + 0.5 * len(vals), str(cluster), fontsize=9)
        y_lower += len(vals) + 10
    ax.axvline(best_sil, color="red", linestyle="--", linewidth=1,
               label=f"mean silhouette = {best_sil:.3f}")
    ax.set_xlabel("Silhouette coefficient")
    ax.set_ylabel("Cluster")
    ax.set_yticks([])
    ax.set_title("Per-cluster silhouette plot")
    ax.legend(loc="lower right", fontsize=8)
    savefig(fig, "figure_09_silhouette_per_cluster.png")

    # ------------------------------------------------- Ward dendrogram
    linkage_matrix = sch.linkage(X_pca, method="ward")
    ward_labels = sch.fcluster(linkage_matrix, best_k, criterion="maxclust")
    ward_sizes = pd.Series(ward_labels).value_counts().sort_index()
    ward_ari = float(adjusted_rand_score(labels, ward_labels))
    summary["ward_cut_sizes"] = [int(v) for v in ward_sizes]
    summary["ward_vs_kmeans_ari"] = ward_ari
    print(f"Ward cut at k={best_k}: sizes {list(ward_sizes)}, ARI vs K-Means = {ward_ari:.3f}")
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    sch.dendrogram(linkage_matrix, truncate_mode="lastp", p=30,
                   show_leaf_counts=True, leaf_font_size=8, ax=ax)
    ax.set_title("Hierarchical clustering dendrogram (Ward linkage, truncated to 30 leaves)")
    ax.set_xlabel("Merged observations (leaf counts in parentheses)")
    ax.set_ylabel("Ward distance")
    savefig(fig, "figure_10_ward_dendrogram.png")

    # ------------------------------------------- DBSCAN k-distance + run
    # Small grid instead of a single setting: eps from three k-distance
    # quantiles, two min_samples values. The headline value stays the
    # (q=0.90, min_samples=5) setting shown in Figure 11.
    grid_results = []
    for min_samples in (5, 10):
        nn = NearestNeighbors(n_neighbors=min_samples).fit(X_pca)
        distances, _ = nn.kneighbors(X_pca)
        kd = np.sort(distances[:, -1])
        for q in (0.85, 0.90, 0.95):
            e = float(np.quantile(kd, q))
            lab = DBSCAN(eps=e, min_samples=min_samples).fit_predict(X_pca)
            grid_results.append({
                "min_samples": min_samples, "eps_quantile": q, "eps": round(e, 2),
                "clusters": int(len(set(lab)) - (1 if -1 in lab else 0)),
                "noise_share": round(float(np.mean(lab == -1)), 4),
            })
    pd.DataFrame(grid_results).to_csv(OUT_DIR / "dbscan_grid.csv", index=False)
    summary["dbscan_grid"] = grid_results
    head = next(r for r in grid_results if r["min_samples"] == 5 and r["eps_quantile"] == 0.90)
    min_samples, eps = 5, head["eps"]
    nn = NearestNeighbors(n_neighbors=min_samples).fit(X_pca)
    kdist = np.sort(nn.kneighbors(X_pca)[0][:, -1])
    summary["dbscan_eps"] = head["eps"]
    summary["dbscan_noise_share"] = head["noise_share"]
    summary["dbscan_cluster_count"] = head["clusters"]
    print("DBSCAN grid:", grid_results)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(kdist, color="#4c72b0")
    ax.axhline(eps, color="red", linestyle="--", linewidth=1, label=f"selected ε = {eps:.2f}")
    ax.set_xlabel("Points sorted by distance")
    ax.set_ylabel(f"Distance to {min_samples}th nearest neighbor")
    ax.set_title("k-distance graph for DBSCAN epsilon estimation")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    savefig(fig, "figure_11_dbscan_k_distance.png")

    # ------------------------------------------- 7. cluster visualizations
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    for cluster in range(best_k):
        mask = labels == cluster
        ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1], s=14, alpha=0.65,
                   color=cmap(cluster), label=f"Cluster {cluster}")
    ax.set_xlabel("t-SNE dimension 1")
    ax.set_ylabel("t-SNE dimension 2")
    ax.set_title("t-SNE projection colored by K-Means cluster assignment")
    ax.legend()
    ax.grid(alpha=0.2)
    savefig(fig, "figure_12_tsne_clusters.png")

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    for cluster in range(best_k):
        mask = labels == cluster
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], s=14, alpha=0.65,
                   color=cmap(cluster), label=f"Cluster {cluster}")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
    ax.set_title("PCA 2D projection colored by K-Means cluster assignment")
    ax.legend()
    ax.grid(alpha=0.2)
    savefig(fig, "figure_13_pca_clusters.png")

    sizes = pd.Series(labels).value_counts().sort_index()
    summary["cluster_sizes"] = {int(k): int(v) for k, v in sizes.items()}
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars = ax.bar(sizes.index.astype(str), sizes.to_numpy(),
                  color=[cmap(i) for i in sizes.index])
    for bar, value in zip(bars, sizes.to_numpy()):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 6,
                f"{value} ({value / len(labels):.0%})", ha="center", fontsize=9)
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Respondents")
    ax.set_title("Cluster size distribution")
    savefig(fig, "figure_14_cluster_sizes.png")

    # ------------------------------------------------ cluster profile heatmap
    onehot_encoded = pd.get_dummies(clean_df[onehot_cols], prefix=onehot_cols, dtype=float)
    cluster_means = onehot_encoded.groupby(labels).mean()
    # Deterministic tie-break: many features tie at spread 1.0, so sorting by
    # value alone would make the selection depend on unstable tie order.
    spread = (cluster_means.max(axis=0) - cluster_means.min(axis=0)).round(10)
    top_features = pd.Index(sorted(spread.index, key=lambda c: (-spread[c], c))[:15])
    profile = cluster_means[top_features]
    profile.T.to_csv(OUT_DIR / "cluster_profile_top_features.csv")

    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    im = ax.imshow(profile.T.to_numpy(), vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(best_k))
    ax.set_xticklabels([f"Cluster {c}" for c in profile.index], fontsize=9)
    short_labels = [short_label(name, onehot_cols) for name in top_features]
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(short_labels, fontsize=8)
    for i in range(profile.shape[1]):
        for j in range(profile.shape[0]):
            val = profile.iloc[j, i]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if val < 0.55 else "black")
    ax.set_title("Cluster profile heatmap: share of respondents per answer\n(top 15 distinguishing one-hot features)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Share within cluster")
    savefig(fig, "figure_15_cluster_profile_heatmap.png")

    # ------------------------------------------- key feature distributions
    key_questions = [
        "have_you_been_diagnosed_with_a_mental_health_condition_by_a_medical_professional",
        "have_you_ever_sought_treatment_for_a_mental_health_issue_from_a_mental_health_professional",
        "do_you_currently_have_a_mental_health_disorder",
        "have_you_had_a_mental_health_disorder_in_the_past",
    ]
    key_questions = [q for q in key_questions if q in clean_df.columns]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    for ax, question in zip(axes.ravel(), key_questions):
        values = clean_df[question].astype(str)
        if set(values.unique()) <= {"0", "1", "0.0", "1.0"}:
            values = values.map(lambda v: "Yes" if v in {"1", "1.0"} else "No")
        table = pd.crosstab(values, labels, normalize="columns")
        x = np.arange(len(table.index))
        width = 0.8 / best_k
        for cluster in range(best_k):
            ax.bar(x + cluster * width, table[cluster].to_numpy(), width,
                   color=cmap(cluster), label=f"Cluster {cluster}")
        ax.set_xticks(x + width * (best_k - 1) / 2)
        ax.set_xticklabels(table.index, fontsize=8)
        ax.set_title(SHORT_LABELS.get(question, question.replace("_", " ")[:70]), fontsize=10)
        ax.set_ylabel("Share within cluster")
        ax.legend(fontsize=7)
    fig.suptitle("Key mental-health questions by cluster", y=0.995)
    savefig(fig, "figure_16_key_feature_distributions.png")

    # ------------- robustness: clustering without the explicit routing indicators
    # This removes only the EXPLICIT missingness indicators (the "Not
    # applicable" dummy columns). Implicit routing traces remain: skipped
    # question blocks are still recognizable as all-zero answer groups, and
    # the two screening questions themselves stay in the matrix. The cleaner
    # complement is the stage-2 clustering of the core workforce below, which
    # holds the two employment screening gates constant (deeper conditional
    # questions keep their own eligibility categories).
    na_cols = [c for c in X_df.columns if c.endswith("_Not applicable")]
    X_nr = StandardScaler().fit_transform(X_df.drop(columns=na_cols).to_numpy())
    pca_nr = PCA(n_components=min(n_components_90, X_nr.shape[1]), random_state=RANDOM_STATE)
    X_nr_pca = pca_nr.fit_transform(X_nr)
    nr_scores = {}
    nr_labels = {}
    for k in ks:  # same candidate range as the main model selection
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        nr_labels[k] = km.fit_predict(X_nr_pca)
        nr_scores[k] = float(silhouette_score(X_nr_pca, nr_labels[k], random_state=RANDOM_STATE))
    # Note: the diagnosis question is itself a clustering input, so this ARI
    # is descriptive agreement with an input feature, not independent
    # validation of the partition.
    diagnosed = clean_df["have_you_been_diagnosed_with_a_mental_health_condition_by_a_medical_professional"]
    summary["no_routing_check"] = {
        "explicit_na_columns_removed": len(na_cols),
        "silhouette_by_k": nr_scores,
        "best_k": int(max(nr_scores, key=nr_scores.get)),
        "k2_ari_vs_diagnosis_descriptive": float(adjusted_rand_score(diagnosed, nr_labels[2])),
    }
    print("Robustness without routing columns:", {k: round(v, 3) for k, v in nr_scores.items()},
          "| k=2 ARI vs diagnosis (descriptive):",
          round(summary["no_routing_check"]["k2_ari_vs_diagnosis_descriptive"], 3))

    # ------------- robustness: scaling sensitivity
    # Standardizing one-hot columns gives rare answers large z-scores and
    # thus extra weight. This check repeats the clustering with the binary
    # columns left unscaled (only age standardized) to see how much the
    # partition depends on that choice.
    X_us = X_df.to_numpy().astype(float).copy()
    num_idx = [i for i, c in enumerate(X_df.columns) if c in numeric_cols]
    if num_idx:
        X_us[:, num_idx] = StandardScaler().fit_transform(X_us[:, num_idx])
    cum_us = np.cumsum(PCA(random_state=RANDOM_STATE).fit(X_us).explained_variance_ratio_)
    n90_us = int(np.searchsorted(cum_us, 0.90) + 1)
    X_us_pca = PCA(n_components=n90_us, random_state=RANDOM_STATE).fit_transform(X_us)
    us_scores = {}
    us_labels = {}
    for k in ks:  # same candidate range as the main model selection
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        us_labels[k] = km.fit_predict(X_us_pca)
        us_scores[k] = float(silhouette_score(X_us_pca, us_labels[k], random_state=RANDOM_STATE))
    us_best_k = int(max(us_scores, key=us_scores.get))
    summary["scaling_sensitivity_check"] = {
        "silhouette_by_k": us_scores,
        "best_k": us_best_k,
        # same cluster count as the selected main solution
        "ari_vs_main_same_k": float(adjusted_rand_score(labels, us_labels[best_k])),
        "ari_best_vs_main": float(adjusted_rand_score(labels, us_labels[us_best_k])),
    }
    print("Scaling sensitivity (unscaled binaries): best k =", us_best_k,
          {k: round(v, 3) for k, v in us_scores.items()},
          f"| ARI vs main at k={best_k}:", round(summary["scaling_sensitivity_check"]["ari_vs_main_same_k"], 3))

    # ------------- descriptive attitude statistics per top-level segment
    willing_col = "how_willing_would_you_be_to_share_with_friends_and_family_that_you_have_a_mental_illness"
    current_col = "do_you_currently_have_a_mental_health_disorder"
    seg_stats = {}
    for cl in sorted(set(labels)):
        part = clean_df[labels == cl]
        seg_stats[int(cl)] = {
            "share_currently_disorder_yes": float((part[current_col] == "Yes").mean()),
            "share_open_to_share": float(part[willing_col].isin(["Somewhat open", "Very open"]).mean()),
        }
    summary["segment_attitude_profile"] = seg_stats
    print("Segment attitudes:", {k: {m: round(v, 3) for m, v in d.items()} for k, d in seg_stats.items()})

    # ------------- stage 2: clustering within the core workforce
    # The three top-level segments are a descriptive partition created by the
    # survey routing. This stage holds the TWO employment screening gates
    # constant (employed, with previous employers). Deeper conditional
    # questions (e.g. coverage questions that depend on the benefits answer)
    # can still carry their own eligibility categories within this subset.
    core_mask = (
        clean_df["are_you_self_employed"].astype(str).isin(["0", "0.0"])
        & clean_df["do_you_have_previous_employers"].astype(str).isin(["1", "1.0"])
    )
    core = clean_df.loc[core_mask].drop(columns=["are_you_self_employed", "do_you_have_previous_employers"]).copy()
    core_cat = [c for c in core.columns if c not in numeric_cols]
    # Same rare-category policy as the main encoding (clean_df was copied
    # before grouping, so it must be re-applied for this subset).
    for col in core_cat:
        if core[col].nunique() > 12:
            freq = core[col].value_counts(normalize=True)
            rare = freq[freq < 0.01].index
            if len(rare):
                core[col] = core[col].where(~core[col].isin(rare), "Other")
    core_parts = [core[[c for c in numeric_cols if c in core.columns]].astype(float)]
    core_parts.append(pd.get_dummies(core[core_cat], prefix=core_cat, dtype=float))
    core_X_df = pd.concat(core_parts, axis=1)
    core_X_df = core_X_df.loc[:, core_X_df.nunique() > 1]
    core_X = StandardScaler().fit_transform(core_X_df.to_numpy())
    core_cum = np.cumsum(PCA(random_state=RANDOM_STATE).fit(core_X).explained_variance_ratio_)
    core_n90 = int(np.searchsorted(core_cum, 0.90) + 1)
    core_pca = PCA(n_components=core_n90, random_state=RANDOM_STATE).fit_transform(core_X)
    core_scores = {}
    core_labels_by_k = {}
    for k in ks:  # same candidate range as the main model selection
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        core_labels_by_k[k] = km.fit_predict(core_pca)
        core_scores[k] = float(silhouette_score(core_pca, core_labels_by_k[k], random_state=RANDOM_STATE))
    core_best_k = int(max(core_scores, key=core_scores.get))
    core_labels = core_labels_by_k[core_best_k]
    core_sizes = pd.Series(core_labels).value_counts().sort_index()
    core_diag = clean_df.loc[core_mask, "have_you_been_diagnosed_with_a_mental_health_condition_by_a_medical_professional"]
    diag_share = pd.crosstab(core_labels, core_diag, normalize="index")
    core_ari_diag = float(adjusted_rand_score(core_diag, core_labels))
    # profile: most distinguishing one-hot answers
    core_means = pd.DataFrame(
        pd.get_dummies(core[core_cat], prefix=core_cat, dtype=float)
    ).groupby(core_labels).mean()
    # Same deterministic tie-break as for the top-level profile heatmap.
    core_spread = (core_means.max(axis=0) - core_means.min(axis=0)).round(10)
    core_ranked = sorted(core_spread.index, key=lambda c: (-core_spread[c], c))
    core_means[pd.Index(core_ranked[:20])].T.to_csv(OUT_DIR / "core_workforce_cluster_profiles.csv")

    core_top = pd.Index(core_ranked[:15])
    core_profile = core_means[core_top]
    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    im = ax.imshow(core_profile.T.to_numpy(), vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(core_best_k))
    ax.set_xticklabels(
        [f"Cluster {c} (n={core_sizes[c]})" for c in core_profile.index], fontsize=9)
    core_short = [short_label(name, core_cat) for name in core_top]
    ax.set_yticks(range(len(core_top)))
    ax.set_yticklabels(core_short, fontsize=8)
    for i in range(core_profile.shape[1]):
        for j in range(core_profile.shape[0]):
            val = core_profile.iloc[j, i]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if val < 0.55 else "black")
    ax.set_title("Core-workforce clusters: share of respondents per answer\n(top 15 distinguishing one-hot features)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Share within cluster")
    savefig(fig, "figure_17_core_workforce_profiles.png")
    pd.DataFrame({"k": list(core_scores), "silhouette_score": list(core_scores.values())}).to_csv(
        OUT_DIR / "core_workforce_model_selection.csv", index=False)
    summary["core_workforce_stage2"] = {
        "respondents": int(core_mask.sum()),
        "silhouette_by_k": core_scores,
        "best_k": core_best_k,
        "cluster_sizes": [int(v) for v in core_sizes],
        "diagnosed_share_by_cluster": {int(i): float(diag_share.loc[i].get("Yes", 0.0)) for i in diag_share.index},
        "ari_vs_diagnosis": core_ari_diag,
    }
    print(f"Core-workforce stage 2: n={core_mask.sum()}, best k={core_best_k}, "
          f"silhouette={core_scores[core_best_k]:.3f}, sizes={list(core_sizes)}, ARI vs diagnosis={core_ari_diag:.3f}")

    # ------------- stage 3: workplace-climate segmentation of employees
    climate_labels = climate_segmentation(clean_df, role_flags, summary)

    # ------------- descriptive stats per top-level segment (ages)
    ages = clean_df[age_col]
    summary["segment_age_profile"] = {
        int(cl): {"median_age": float(ages[labels == cl].median()),
                  "share_25_or_younger": float((ages[labels == cl] <= 25).mean())}
        for cl in sorted(set(labels))
    }

    # ------------------------------------------------------- 8. outputs
    clustered = clean_df.copy()
    clustered["cluster"] = labels
    clustered["climate_segment"] = climate_labels  # empty for the self-employed
    clustered.to_csv(OUT_DIR / "clustered_respondents.csv", index=False)

    pd.DataFrame({
        "code": [f"q{i + 1:02d}" for i in range(len(clean_df.columns))],
        "question": clean_df.columns,
    }).to_csv(OUT_DIR / "column_descriptions.csv", index=False)

    summary["final_rows"] = int(len(clean_df))
    with (OUT_DIR / "analysis_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("\nDone. Figures in figures/, tables in outputs/.")


if __name__ == "__main__":
    main()
