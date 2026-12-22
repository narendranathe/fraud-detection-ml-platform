-- Apply after docker/init-db.sql. A manifest is the list the scorer was given.
CREATE TABLE report_batch (
    batch_id text PRIMARY KEY,
    required_model text NOT NULL
);
CREATE TABLE expected_score (
    batch_id text REFERENCES report_batch,
    transaction_id varchar(50) NOT NULL,
    PRIMARY KEY (batch_id, transaction_id)
);
-- A revision is a completed measurement. Never update an older revision.
CREATE TABLE coverage_history (
    batch_id text REFERENCES report_batch,
    revision bigint NOT NULL CHECK (revision > 0),
    expected_count bigint NOT NULL CHECK (expected_count >= 0),
    missing_count bigint NOT NULL CHECK (missing_count >= 0),
    wrong_model_count bigint NOT NULL CHECK (wrong_model_count >= 0),
    PRIMARY KEY (batch_id, revision),
    CHECK (missing_count + wrong_model_count <= expected_count)
);
