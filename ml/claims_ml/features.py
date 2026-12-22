"""Build provider-level features in SQL: ml.provider_features (one row per provider).

The Kaggle labels are per provider (`PotentialFraud`), so claims are aggregated per provider.
Features only use claim and beneficiary data, never the label, so there is no target leakage.

Usage: python -m claims_ml.features
"""

from __future__ import annotations

from claims_ml.db import connect

# Human-readable names, shown as reason codes to investigators.
FEATURE_LABELS = {
    "n_claims": "Number of claims",
    "n_ip_claims": "Number of inpatient claims",
    "ip_share": "Share of claims that are inpatient",
    "n_benes": "Number of distinct patients",
    "claims_per_bene": "Claims per patient",
    "total_reimbursed": "Total amount reimbursed",
    "mean_reimbursed": "Average reimbursement per claim",
    "max_reimbursed": "Largest single reimbursement",
    "std_reimbursed": "Variation of reimbursement amounts",
    "mean_ip_reimbursed": "Average inpatient reimbursement",
    "mean_op_reimbursed": "Average outpatient reimbursement",
    "mean_deductible": "Average deductible paid",
    "mean_claim_days": "Average claim duration (days)",
    "mean_los_days": "Average inpatient length of stay (days)",
    "n_attending": "Number of distinct attending physicians",
    "claims_per_attending": "Claims per attending physician",
    "op_physician_share": "Share of claims with an operating physician",
    "mean_n_dx": "Average diagnosis codes per claim",
    "mean_n_px": "Average procedure codes per claim",
    "distinct_dx_per_claim": "Diagnosis code variety per claim",
    "mean_bene_age": "Average patient age",
    "deceased_share": "Share of patients with a date of death",
    "mean_chronic_conds": "Average chronic conditions per patient",
    "renal_share": "Share of patients with renal disease",
    "n_bene_states": "Number of patient home states",
    "mean_physician_provider_count": "Providers per attending physician (network spread)",
    "same_day_repeat_share": "Share of repeated same-day claims for a patient",
}

DX = [f"clm_diagnosis_code_{i}" for i in range(1, 11)]
PX = [f"clm_procedure_code_{i}" for i in range(1, 7)]
CHRONIC = [
    "chronic_cond_alzheimer", "chronic_cond_heartfailure", "chronic_cond_kidney_disease",
    "chronic_cond_cancer", "chronic_cond_obstr_pulmonary", "chronic_cond_depression",
    "chronic_cond_diabetes", "chronic_cond_ischemic_heart", "chronic_cond_osteoporasis",
    "chronic_cond_rheumatoidarthritis", "chronic_cond_stroke",
]


def _v(col: str) -> str:
    """Raw columns are TEXT; treat '' and 'NA' as NULL."""
    return f"NULLIF(NULLIF({col}, ''), 'NA')"


def _claims_select(kind: str, table: str) -> str:
    ip = kind == "ip"
    dx = ", ".join(_v(c) for c in DX)
    px = ", ".join(_v(c) for c in PX)
    return f"""
    SELECT '{kind}' AS kind, provider, bene_id, claim_id,
           {_v('claim_start_dt')}::date AS start_dt,
           {_v('claim_end_dt')}::date   AS end_dt,
           {_v('insc_claim_amt_reimbursed')}::numeric AS amt,
           {_v('deductible_amt_paid')}::numeric       AS ded,
           {_v('attending_physician')} AS attending,
           {_v('operating_physician')} AS operating,
           {f"{_v('admission_dt')}::date" if ip else 'NULL::date'} AS admit_dt,
           {f"{_v('discharge_dt')}::date" if ip else 'NULL::date'} AS discharge_dt,
           num_nonnulls({dx}) AS n_dx,
           num_nonnulls({px}) AS n_px,
           ARRAY_REMOVE(ARRAY[{dx}], NULL) AS dx_codes
    FROM raw.{table}"""


def build_sql() -> str:
    chronic = " + ".join(f"(CASE WHEN {c} = '1' THEN 1 ELSE 0 END)" for c in CHRONIC)
    return f"""
DROP TABLE IF EXISTS ml.provider_features;
CREATE TABLE ml.provider_features AS
WITH claims AS (
    {_claims_select('ip', 'fraud_train_inpatient')}
    UNION ALL
    {_claims_select('op', 'fraud_train_outpatient')}
),
bene AS (
    SELECT bene_id,
           {_v('dob')}::date AS dob,
           {_v('dod')} IS NOT NULL AS deceased,
           ({chronic}) AS n_chronic,
           renal_disease_indicator = 'Y' AS renal,
           state
    FROM raw.fraud_train_beneficiary
),
physician_spread AS (            -- how many providers each attending physician bills through
    SELECT attending, COUNT(DISTINCT provider) AS n_providers
    FROM claims WHERE attending IS NOT NULL GROUP BY attending
),
same_day AS (                     -- same patient, same provider, same start date, more than once
    SELECT provider, SUM(cnt - 1) AS repeats
    FROM (SELECT provider, bene_id, start_dt, COUNT(*) AS cnt FROM claims GROUP BY 1, 2, 3) t
    WHERE cnt > 1 GROUP BY provider
),
dx_variety AS (
    SELECT provider, COUNT(DISTINCT code) AS n_distinct_dx
    FROM claims, UNNEST(dx_codes) AS code GROUP BY provider
),
agg AS (
    SELECT c.provider,
           COUNT(*)                                             AS n_claims,
           COUNT(*) FILTER (WHERE kind = 'ip')                  AS n_ip_claims,
           AVG((kind = 'ip')::int)                              AS ip_share,
           COUNT(DISTINCT c.bene_id)                            AS n_benes,
           SUM(amt)                                             AS total_reimbursed,
           AVG(amt)                                             AS mean_reimbursed,
           MAX(amt)                                             AS max_reimbursed,
           COALESCE(STDDEV_SAMP(amt), 0)                        AS std_reimbursed,
           COALESCE(AVG(amt) FILTER (WHERE kind = 'ip'), 0)     AS mean_ip_reimbursed,
           COALESCE(AVG(amt) FILTER (WHERE kind = 'op'), 0)     AS mean_op_reimbursed,
           AVG(COALESCE(ded, 0))                                AS mean_deductible,
           AVG(end_dt - start_dt)                               AS mean_claim_days,
           COALESCE(AVG(discharge_dt - admit_dt), 0)            AS mean_los_days,
           COUNT(DISTINCT c.attending)                          AS n_attending,
           AVG((operating IS NOT NULL)::int)                    AS op_physician_share,
           AVG(n_dx)                                            AS mean_n_dx,
           AVG(n_px)                                            AS mean_n_px,
           AVG(EXTRACT(YEAR FROM AGE(start_dt, b.dob)))         AS mean_bene_age,
           AVG(b.deceased::int)                                 AS deceased_share,
           AVG(b.n_chronic)                                     AS mean_chronic_conds,
           AVG(b.renal::int)                                    AS renal_share,
           COUNT(DISTINCT b.state)                              AS n_bene_states,
           COALESCE(AVG(ps.n_providers), 0)                     AS mean_physician_provider_count
    FROM claims c
    LEFT JOIN bene b             ON b.bene_id = c.bene_id
    LEFT JOIN physician_spread ps ON ps.attending = c.attending
    GROUP BY c.provider
)
SELECT a.provider,
       (l.potential_fraud = 'Yes')                                   AS is_fraud,
       a.n_claims, a.n_ip_claims, a.ip_share, a.n_benes,
       a.n_claims::numeric / NULLIF(a.n_benes, 0)                    AS claims_per_bene,
       a.total_reimbursed, a.mean_reimbursed, a.max_reimbursed, a.std_reimbursed,
       a.mean_ip_reimbursed, a.mean_op_reimbursed, a.mean_deductible,
       a.mean_claim_days, a.mean_los_days, a.n_attending,
       a.n_claims::numeric / NULLIF(a.n_attending, 0)                AS claims_per_attending,
       a.op_physician_share, a.mean_n_dx, a.mean_n_px,
       COALESCE(dv.n_distinct_dx, 0)::numeric / a.n_claims           AS distinct_dx_per_claim,
       a.mean_bene_age, a.deceased_share, a.mean_chronic_conds, a.renal_share, a.n_bene_states,
       a.mean_physician_provider_count,
       COALESCE(sd.repeats, 0)::numeric / a.n_claims                 AS same_day_repeat_share
FROM agg a
JOIN raw.fraud_train_labels l ON l.provider = a.provider
LEFT JOIN same_day   sd ON sd.provider = a.provider
LEFT JOIN dx_variety dv ON dv.provider = a.provider;

ALTER TABLE ml.provider_features ADD PRIMARY KEY (provider);
"""


def main() -> None:
    with connect() as conn:
        conn.execute(build_sql())
        n, pos = conn.execute(
            "SELECT COUNT(*), SUM(is_fraud::int) FROM ml.provider_features"
        ).fetchone()
    print(f"ml.provider_features: {n:,} providers, {pos:,} labelled fraud ({pos / n:.1%})")


if __name__ == "__main__":
    main()
