-- SQLite audit of one expected batch and an export of prediction receipts.
-- An exact retry is harmless. Two different receipts for the same ID are not.
WITH versions AS (
    SELECT DISTINCT transaction_id, created_us, model_version, prediction
    FROM receipts
), by_id AS (
    SELECT transaction_id, COUNT(*) AS variants
    FROM versions GROUP BY transaction_id
)
SELECT
    (SELECT COUNT(*) FROM expected) AS expected,
    (SELECT COUNT(*) FROM receipts) AS received,
    (SELECT COUNT(*) FROM receipts) - (SELECT COUNT(*) FROM versions) AS duplicate_replays,
    (SELECT COUNT(*) FROM expected e LEFT JOIN by_id b USING(transaction_id)
        WHERE b.transaction_id IS NULL) AS missing,
    (SELECT COUNT(*) FROM by_id b LEFT JOIN expected e USING(transaction_id)
        WHERE e.transaction_id IS NULL) AS unexpected,
    (SELECT COUNT(*) FROM by_id WHERE variants > 1) AS conflicting,
    (SELECT COUNT(*) FROM versions WHERE model_version <> :version) AS wrong_version,
    (SELECT MIN(created_us) FROM versions) AS oldest,
    (SELECT MAX(created_us) FROM versions) AS newest;
