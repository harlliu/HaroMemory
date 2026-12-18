/// Lightweight, deterministic, zero-dependency token estimator suited for mobile/edge devices.
/// Approximates modern BPE tokenizers (Qwen / Llama / Gemma) for both CJK and Latin text:
/// - CJK / fullwidth characters: ~0.75-1.0 token each (conservatively 1.0 to avoid window overflow)
/// - ASCII / Latin words: ~4 chars per token
pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let mut cjk_chars: usize = 0;
    let mut other_chars: usize = 0;
    for ch in text.chars() {
        let cp = ch as u32;
        if (0x4E00..=0x9FFF).contains(&cp)
            || (0x3400..=0x4DBF).contains(&cp)
            || (0x3000..=0x30FF).contains(&cp)
            || (0xAC00..=0xD7AF).contains(&cp)
            || (0x1100..=0x11FF).contains(&cp)
            || (0xFF00..=0xFFEF).contains(&cp)
        {
            cjk_chars += 1;
        } else {
            other_chars += 1;
        }
    }
    let latin_est = other_chars.div_ceil(4);
    (cjk_chars + latin_est).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimates_english_and_chinese_sensibly() {
        let zh = estimate_tokens("数据库连接池耗尽排查经验");
        assert!((10..=15).contains(&zh));
        let en = estimate_tokens("PostgreSQL connection pool tuning guide");
        assert!((8..=14).contains(&en));
        assert_eq!(estimate_tokens(""), 0);
    }
}
