-- One row per declared batch, even if its manifest never arrived.
-- Both joins are one-to-one per transaction because each input has a unique key.
SELECT b.batch_id, COUNT(e.transaction_id) AS expected_count,
       SUM(CASE WHEN e.transaction_id IS NOT NULL AND p.transaction_id IS NULL
                THEN 1 ELSE 0 END) AS missing_count,
       SUM(CASE WHEN p.transaction_id IS NOT NULL AND p.model_version <> b.required_model
                THEN 1 ELSE 0 END) AS wrong_model_count
FROM report_batch b
LEFT JOIN expected_score e ON b.batch_id = e.batch_id
LEFT JOIN predictions p ON e.transaction_id = p.transaction_id
WHERE b.batch_id = %s
GROUP BY b.batch_id
