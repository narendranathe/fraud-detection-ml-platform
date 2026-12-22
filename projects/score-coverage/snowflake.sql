-- Downstream view over immutable snapshots replicated from PostgreSQL.
-- The export must preserve uniqueness of (batch_id, revision).
CREATE OR REPLACE VIEW latest_score_coverage AS
SELECT batch_id, revision, expected_count, missing_count, wrong_model_count,
       CASE WHEN expected_count = 0 THEN 'EMPTY'
            WHEN missing_count > 0 OR wrong_model_count > 0 THEN 'INCOMPLETE'
            ELSE 'COVERED' END AS coverage_status
FROM coverage_history
QUALIFY ROW_NUMBER() OVER (PARTITION BY batch_id ORDER BY revision DESC) = 1;
