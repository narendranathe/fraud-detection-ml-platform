-- Run after validating and deduplicating processor event IDs.
WITH net AS (
  SELECT batch, currency, merchant,
         SUM(CASE kind WHEN 'charge' THEN cents WHEN 'refund' THEN -cents
                       WHEN 'fee' THEN -cents ELSE 0 END) AS expected,
         SUM(CASE WHEN kind = 'payout' THEN cents ELSE 0 END) AS paid
  FROM events
  GROUP BY batch, currency, merchant
)
SELECT *, MAX(expected - paid, 0) AS short, MAX(paid - expected, 0) AS excess
FROM net
ORDER BY batch,currency,merchant;
