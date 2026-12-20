//! Batch comparison harness. No database credentials and no write actions.
mod policy;
use std::io::{self, BufRead};

fn bit(raw: &str) -> Result<bool, &'static str> {
    match raw {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err("binary flags required"),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for line in io::stdin().lock().lines() {
        let row = line?;
        let cols: Vec<_> = row.split_whitespace().collect();
        if cols.len() != 3 {
            return Err("expected age_us, complete, approved".into());
        }
        let age = cols[0].parse::<u64>()?;
        let complete = bit(cols[1])?;
        let approved = bit(cols[2])?;
        let correct = policy::evaluate(age, complete, approved);
        // Deliberate mutations, only for the browser example's comparison grid.
        let strict = policy::evaluate(age.saturating_add(1), complete, approved);
        let skip = policy::evaluate(age, complete, true);
        println!("{} {} {}", correct, strict, skip);
    }
    Ok(())
}
