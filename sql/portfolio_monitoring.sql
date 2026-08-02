-- Query 1: Overall portfolio summary
SELECT
    COUNT(*) AS total_accounts,
    SUM(actual_bad) AS bad_outcomes,
    ROUND(AVG(actual_bad) * 100, 4) AS actual_bad_rate_pct,
    ROUND(AVG(predicted_pd) * 100, 4) AS average_predicted_pd_pct,
    ROUND(SUM(predicted_pd * 10000 * 0.60), 2) AS expected_loss_usd,
    ROUND(SUM(actual_bad * 10000 * 0.60), 2) AS realized_loss_usd
FROM scored_portfolio;


-- Query 2: Performance by predicted-risk band
WITH risk_bands AS (
    SELECT
        actual_bad,
        predicted_pd,
        CASE
            WHEN predicted_pd < 0.03 THEN '1. Below 3%'
            WHEN predicted_pd < 0.05 THEN '2. 3% to 5%'
            WHEN predicted_pd < 0.10 THEN '3. 5% to 10%'
            WHEN predicted_pd < 0.20 THEN '4. 10% to 20%'
            ELSE '5. 20% and above'
        END AS risk_band
    FROM scored_portfolio
)
SELECT
    risk_band,
    COUNT(*) AS accounts,
    SUM(actual_bad) AS bad_outcomes,
    ROUND(AVG(predicted_pd) * 100, 4) AS average_predicted_pd_pct,
    ROUND(AVG(actual_bad) * 100, 4) AS actual_bad_rate_pct
FROM risk_bands
GROUP BY risk_band
ORDER BY risk_band;


-- Query 3: Risk-decile monitoring
WITH ranked_accounts AS (
    SELECT
        actual_bad,
        predicted_pd,
        NTILE(10) OVER (ORDER BY predicted_pd DESC) AS risk_decile
    FROM scored_portfolio
)
SELECT
    risk_decile,
    COUNT(*) AS accounts,
    SUM(actual_bad) AS bad_outcomes,
    ROUND(AVG(predicted_pd) * 100, 4) AS average_predicted_pd_pct,
    ROUND(AVG(actual_bad) * 100, 4) AS actual_bad_rate_pct
FROM ranked_accounts
GROUP BY risk_decile
ORDER BY risk_decile;


-- Query 4: Credit-policy trade-off matrix
WITH policies AS (
    SELECT 'Approve all benchmark' AS policy, 1.000000 AS pd_cutoff
    UNION ALL
    SELECT 'Approximately 14% expected-loss reduction', 0.685128
    UNION ALL
    SELECT 'Approximately 90% approval volume', 0.113576
)
SELECT
    p.policy,
    p.pd_cutoff,
    SUM(CASE WHEN s.predicted_pd <= p.pd_cutoff THEN 1 ELSE 0 END)
        AS approved_accounts,
    SUM(CASE WHEN s.predicted_pd > p.pd_cutoff THEN 1 ELSE 0 END)
        AS rejected_accounts,
    ROUND(
        100.0 * SUM(CASE WHEN s.predicted_pd <= p.pd_cutoff THEN 1 ELSE 0 END)
        / COUNT(*),
        4
    ) AS approval_rate_pct,
    ROUND(
        100.0 * SUM(
            CASE
                WHEN s.predicted_pd <= p.pd_cutoff THEN s.actual_bad
                ELSE 0
            END
        )
        / NULLIF(
            SUM(CASE WHEN s.predicted_pd <= p.pd_cutoff THEN 1 ELSE 0 END),
            0
        ),
        4
    ) AS approved_bad_rate_pct,
    ROUND(
        SUM(
            CASE
                WHEN s.predicted_pd <= p.pd_cutoff
                THEN s.predicted_pd * 10000 * 0.60
                ELSE 0
            END
        ),
        2
    ) AS approved_expected_loss_usd,
    ROUND(
        100.0 * (
            1.0 -
            SUM(
                CASE
                    WHEN s.predicted_pd <= p.pd_cutoff
                    THEN s.predicted_pd * 10000 * 0.60
                    ELSE 0
                END
            ) / SUM(s.predicted_pd * 10000 * 0.60)
        ),
        4
    ) AS expected_loss_reduction_pct,
    ROUND(
        100.0 * SUM(
            CASE
                WHEN s.predicted_pd > p.pd_cutoff THEN s.actual_bad
                ELSE 0
            END
        ) / SUM(s.actual_bad),
        4
    ) AS bad_capture_rate_pct
FROM policies AS p
CROSS JOIN scored_portfolio AS s
GROUP BY p.policy, p.pd_cutoff
ORDER BY p.pd_cutoff DESC;
