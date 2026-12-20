//! Read-only release policy. Input equality checks happen in audit.sql.
//! Each bit describes a checkpoint, so a final hold cannot mask another error.

pub const LIMIT_US: u64 = 900_000_000;

pub fn evaluate(age_us: u64, complete: bool, approved: bool) -> u8 {
    let fresh = age_us <= LIMIT_US;
    (fresh as u8)
        | ((complete as u8) << 1)
        | ((approved as u8) << 2)
        | (((fresh && complete && approved) as u8) << 3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cutoff_has_microsecond_precision() {
        assert_eq!(evaluate(LIMIT_US - 1, true, true), 15);
        assert_eq!(evaluate(LIMIT_US, true, true), 15);
        assert_eq!(evaluate(LIMIT_US + 1, true, true), 6);
    }

    #[test]
    fn both_missing_approval_and_missing_scores_block_release() {
        assert_eq!(evaluate(100, false, false), 1);
        assert_eq!(evaluate(100, true, false), 3);
        assert_eq!(evaluate(100, false, true), 5);
        assert_eq!(evaluate(u64::MAX, false, false), 0);
    }
}
