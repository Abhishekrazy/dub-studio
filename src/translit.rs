//! Instant client-side Quillpad-style Hinglish -> Devanagari transliterator.

use std::sync::OnceLock;
use std::collections::HashMap;

fn words_map() -> &'static HashMap<&'static str, &'static str> {
    static MAP: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut m = HashMap::new();
        let pairs: &[(&str, &str)] = &[
            ("kya", "क्या"), ("kyun", "क्यों"), ("kyon", "क्यों"), ("kaise", "कैसे"),
            ("kahan", "कहाँ"), ("kab", "कब"), ("kaun", "कौन"), ("main", "मैं"),
            ("mein", "में"), ("mai", "मैं"), ("mujhe", "मुझे"), ("hum", "हम"),
            ("humein", "हमें"), ("tum", "तुम"), ("tumhe", "तुम्हें"), ("aap", "आप"),
            ("aapko", "आपको"), ("wo", "वो"), ("vo", "वो"), ("ye", "ये"),
            ("yah", "यह"), ("yeh", "यह"), ("hai", "है"), ("hain", "हैं"),
            ("tha", "था"), ("thi", "थी"), ("the", "थे"), ("hoon", "हूँ"),
            ("ho", "हो"), ("hoga", "होगा"), ("hogi", "होगी"), ("hua", "हुआ"),
            ("hui", "हुई"), ("nahi", "नहीं"), ("nahin", "नहीं"), ("haan", "हाँ"),
            ("han", "हाँ"), ("aur", "और"), ("ya", "या"), ("lekin", "लेकिन"),
            ("par", "पर"), ("kyunki", "क्योंकि"), ("kyonki", "क्योंकि"), ("kar", "कर"),
            ("karo", "करो"), ("karna", "करना"), ("karta", "करता"), ("karti", "करती"),
            ("karte", "करते"), ("kiya", "किया"), ("diya", "दिया"), ("dena", "देना"),
            ("do", "दो"), ("lo", "लो"), ("lena", "लेना"), ("ja", "जा"),
            ("jao", "जाओ"), ("jana", "जाना"), ("aao", "आओ"), ("aana", "आना"),
            ("aaya", "आया"), ("aayi", "आई"), ("gaya", "गया"), ("bahut", "बहुत"),
            ("thoda", "थोड़ा"), ("achha", "अच्छा"), ("accha", "अच्छा"), ("bura", "बुरा"),
            ("yahan", "यहाँ"), ("wahan", "वहाँ"), ("ab", "अब"), ("phir", "फिर"),
            ("pehle", "पहले"), ("baad", "बाद"), ("saath", "साथ"), ("bina", "बिना"),
            ("liye", "लिए"), ("madad", "मदद"), ("intezaar", "इंतज़ार"), ("shukriya", "शुक्रिया"),
            ("sorry", "सॉरी"), ("please", "प्लीज़"), ("hello", "हैलो"), ("theek", "ठीक"),
            ("thik", "ठीक"), ("sach", "सच"), ("jhooth", "झूठ"), ("dost", "दोस्त"),
            ("dushman", "दुश्मन"), ("ghar", "घर"), ("paani", "पानी"), ("khana", "खाना"),
            ("raasta", "रास्ता"), ("school", "स्कूल"), ("maa", "माँ"), ("papa", "पापा"),
            ("beta", "बेटा"), ("beti", "बेटी"), ("bhai", "भाई"), ("behen", "बहन"),
            ("ladka", "लड़का"), ("ladki", "लड़की"), ("aadmi", "आदमी"), ("aurat", "औरत"),
            ("baat", "बात"), ("kaam", "काम"), ("samay", "समय"), ("din", "दिन"),
            ("raat", "रात"), ("subah", "सुबह"), ("shaam", "शाम"), ("haath", "हाथ"),
            ("aankh", "आँख"), ("dil", "दिल"), ("janta", "जानता"), ("jaanta", "जानता"),
            ("janti", "जानती"), ("dekha", "देखा"), ("hona", "होना"), ("wala", "वाला"),
            ("sar", "सिर"), ("zinda", "ज़िंदा"), ("maut", "मौत"), ("jaldi", "जल्दी"),
            ("der", "देर"), ("zaroori", "ज़रूरी"), ("zaroorat", "ज़रूरत"), ("mumkin", "मुमकिन"),
            ("khatam", "ख़त्म"), ("shuru", "शुरू"), ("istemal", "इस्तेमाल"), ("koshish", "कोशिश"),
            ("faisla", "फ़ैसला"), ("sawaal", "सवाल"), ("jawaab", "जवाब"), ("khabar", "ख़बर"),
            ("halaat", "हालात"), ("mauka", "मौक़ा"), ("fikr", "फ़िक्र"), ("hairani", "हैरानी"),
            ("gussa", "ग़ुस्सा"), ("dar", "डर"), ("khush", "ख़ुश"), ("nafrat", "नफ़रत"),
            ("pyaar", "प्यार"), ("pyar", "प्यार"), ("koi", "कोई"), ("kuch", "कुछ"),
            ("kuchh", "कुछ"), ("sab", "सब"), ("sabhi", "सभी"), ("abhi", "अभी"),
            ("chahiye", "चाहिए"), ("chahta", "चाहता"), ("chahti", "चाहती"), ("sakta", "सकता"),
            ("sakti", "सकती"), ("raha", "रहा"), ("rahi", "रही"), ("rahe", "रहे"),
            ("bach", "बच"), ("bhaag", "भाग"), ("ruko", "रुको"), ("chalo", "चलो"),
            ("dekho", "देखो"), ("suno", "सुनो"), ("bolo", "बोलो"), ("mat", "मत"),
            ("matlab", "मतलब"), ("naam", "नाम"), ("turant", "तुरंत"), ("peeche", "पीछे"),
            ("aage", "आगे"), ("upar", "ऊपर"), ("neeche", "नीचे"), ("andar", "अंदर"),
            ("bahar", "बाहर"), ("saaf", "साफ़"), ("ganda", "गंदा"), ("naya", "नया"),
            ("purana", "पुराना"), ("bada", "बड़ा"), ("chhota", "छोटा"), ("lamba", "लंबा"),
            ("mera", "मेरा"), ("meri", "मेरी"), ("mere", "मेरे"), ("tera", "तेरा"),
            ("teri", "तेरी"), ("tere", "तेरे"), ("uska", "उसका"), ("uski", "उसकी"),
            ("uske", "उसके"), ("iska", "इसका"), ("iski", "इसकी"), ("iske", "इसके"),
            ("hamara", "हमारा"), ("humara", "हमारा"), ("tumhara", "तुम्हारा"), ("apna", "अपना"),
            ("apni", "अपनी"), ("apne", "अपने"), ("yehi", "यही"), ("wahi", "वही"),
            ("kitna", "कितना"), ("kitni", "कितनी"), ("kaafi", "काफ़ी"), ("bilkul", "बिल्कुल"),
            ("shayad", "शायद"), ("batao", "बताओ"), ("bataya", "बताया"), ("samjho", "समझो"),
            ("samajh", "समझ"), ("socho", "सोचो"), ("socha", "सोचा"), ("lagta", "लगता"),
            ("lagti", "लगती"), ("paas", "पास"), ("door", "दूर"), ("waqt", "वक़्त"),
            ("jagah", "जगह"), ("cheez", "चीज़"), ("log", "लोग"), ("duniya", "दुनिया"),
            ("zindagi", "ज़िंदगी"), ("khushi", "ख़ुशी"), ("dukh", "दुख"), ("yaar", "यार"),
            ("namaste", "नमस्ते"), ("dhanyavaad", "धन्यवाद"), ("alvida", "अलविदा"),
            ("kripya", "कृपया"), ("maaf", "माफ़"), ("karunga", "करूँगा"), ("karungi", "करूँगी"),
            ("karenge", "करेंगे"), ("jaunga", "जाऊँगा"), ("jaungi", "जाऊँगी"), ("jayenge", "जाएंगे"),
            ("raho", "रहो"), ("rehta", "रहता"), ("rehti", "रहती"), ("khud", "ख़ुद"),
            ("sirf", "सिर्फ़"), ("bas", "बस"), ("toh", "तो"), ("hi", "ही"),
            ("bhi", "भी"), ("tak", "तक"), ("zaroor", "ज़रूर"), ("chup", "चुप"),
            ("rukiye", "रुकिए"), ("chaliye", "चलिए"), ("aaiye", "आइए"), ("dekhiye", "देखिए"),
            ("suniye", "सुनिए"), ("bataiye", "बताइए"), ("jahan", "जहाँ"), ("tahan", "तहाँ"),
            ("jab", "जब"), ("tab", "तब"), ("isliye", "इसलिए"), ("agar", "अगर"),
            ("magar", "मगर"), ("phirse", "फिरसे"), ("ek", "एक"), ("teen", "तीन"),
            ("chaar", "चार"), ("paanch", "पाँच"), ("saat", "सात"), ("aath", "आठ"),
            ("nau", "नौ"), ("das", "दस"), ("hindi", "हिंदी"), ("english", "अंग्रेज़ी"),
        ];
        for (k, v) in pairs {
            m.insert(*k, *v);
        }
        m
    })
}

pub fn to_devanagari_word(word: &str) -> String {
    let key = word.to_ascii_lowercase();
    if key.is_empty() {
        return String::new();
    }
    if let Some(&w) = words_map().get(key.as_str()) {
        return w.to_owned();
    }

    let tokens: &[&str] = &[
        "ksh", "chh", "gy", "kh", "gh", "ch", "jh", "th", "dh", "ph", "bh", "sh", "rh",
        "ng", "aa", "ee", "ii", "oo", "uu", "ai", "au",
    ];

    let vowel = |t: &str| -> Option<(&'static str, &'static str)> {
        match t {
            "a" => Some(("अ", "")),
            "aa" => Some(("आ", "ा")),
            "i" => Some(("इ", "ि")),
            "ee" | "ii" => Some(("ई", "ी")),
            "u" => Some(("उ", "ु")),
            "oo" | "uu" => Some(("ऊ", "ू")),
            "e" => Some(("ए", "े")),
            "ai" => Some(("ऐ", "ै")),
            "o" => Some(("ओ", "ो")),
            "au" => Some(("औ", "ौ")),
            _ => None,
        }
    };

    let cons = |t: &str| -> Option<&'static str> {
        match t {
            "ksh" => Some("क्ष"), "chh" => Some("छ"), "gy" => Some("ज्ञ"),
            "kh" => Some("ख"), "gh" => Some("घ"), "ch" => Some("च"),
            "jh" => Some("झ"), "th" => Some("थ"), "dh" => Some("ध"),
            "ph" => Some("फ"), "bh" => Some("भ"), "sh" => Some("श"), "rh" => Some("ढ़"),
            "b" => Some("ब"), "c" | "k" => Some("क"), "d" => Some("द"), "f" => Some("फ़"),
            "g" => Some("ग"), "h" => Some("ह"), "j" => Some("ज"), "l" => Some("ल"),
            "m" => Some("म"), "n" => Some("न"), "p" => Some("प"), "q" => Some("क़"),
            "r" => Some("र"), "s" => Some("स"), "t" => Some("त"), "v" | "w" => Some("व"),
            "x" => Some("क्स"), "y" => Some("य"), "z" => Some("ज़"),
            _ => None,
        }
    };

    let bytes = key.as_bytes();
    let mut out = String::new();
    let mut i = 0usize;
    let mut pending = false;

    while i < bytes.len() {
        let rest = &key[i..];
        let mut hit = None;
        for &tok in tokens {
            if rest.starts_with(tok) {
                hit = Some(tok);
                break;
            }
        }
        if let Some(tok) = hit {
            if tok == "ng" {
                out.push_str(if i == 0 { "अंग" } else { "ंग" });
                pending = false;
            } else if let Some((ind, matra)) = vowel(tok) {
                out.push_str(if pending { matra } else { ind });
                pending = false;
            } else if let Some(c) = cons(tok) {
                if pending {
                    out.push('्');
                }
                out.push_str(c);
                pending = true;
            }
            i += tok.len();
            continue;
        }
        let ch = &key[i..i + 1];
        if let Some((ind, matra)) = vowel(ch) {
            out.push_str(if pending { matra } else { ind });
            pending = false;
        } else if let Some(c) = cons(ch) {
            if pending {
                out.push('्');
            }
            out.push_str(c);
            pending = true;
        } else {
            out.push_str(ch);
            pending = false;
        }
        i += 1;
    }
    out
}

pub fn to_devanagari_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut word = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphabetic() {
            word.push(ch);
        } else {
            if !word.is_empty() {
                out.push_str(&to_devanagari_word(&word));
                word.clear();
            }
            out.push(ch);
        }
    }
    if !word.is_empty() {
        out.push_str(&to_devanagari_word(&word));
    }
    out
}

/// If the user just typed a separator character (space, punctuation, newline) right after
/// an ASCII Latin word before `cursor_char_idx`, convert that completed word to Devanagari
/// and return the new cursor char index.
pub fn convert_word_at_cursor(
    text: &mut String,
    cursor_char_idx: usize,
    skip_word: Option<&str>,
) -> Option<usize> {
    let byte_pos = text
        .char_indices()
        .nth(cursor_char_idx)
        .map(|(i, _)| i)
        .unwrap_or(text.len());
    let before = &text[..byte_pos];
    let last_ch = before.chars().last()?;
    let is_sep = last_ch.is_whitespace()
        || matches!(last_ch, '.' | ',' | '?' | '!' | ';' | ':' | '-' | ')' | ']' | '"');
    if !is_sep {
        return None;
    }
    let prefix_len = byte_pos - last_ch.len_utf8();
    let prefix = &text[..prefix_len];
    let start = prefix
        .char_indices()
        .rev()
        .take_while(|(_, c)| c.is_ascii_alphabetic())
        .last()
        .map(|(idx, _)| idx)?;
    let word = &prefix[start..];
    if word.is_empty() || skip_word == Some(word) {
        return None;
    }
    let hindi = to_devanagari_word(word);
    text.replace_range(start..prefix_len, &hindi);
    let new_byte_pos = start + hindi.len() + last_ch.len_utf8();
    Some(text[..new_byte_pos].chars().count())
}

/// Returns any trailing ASCII Latin word immediately before `cursor_char_idx`.
pub fn latin_word_at_cursor(text: &str, cursor_char_idx: usize) -> Option<(usize, usize, String)> {
    let byte_pos = text
        .char_indices()
        .nth(cursor_char_idx)
        .map(|(i, _)| i)
        .unwrap_or(text.len());
    let before = &text[..byte_pos];
    let start = before
        .char_indices()
        .rev()
        .take_while(|(_, c)| c.is_ascii_alphabetic())
        .last()
        .map(|(idx, _)| idx)?;
    let w = &before[start..];
    if w.is_empty() { None } else { Some((start, byte_pos, w.to_owned())) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quillpad_words_and_cursor() {
        assert_eq!(to_devanagari_text("kya tum theek ho?"), "क्या तुम ठीक हो?");
        assert_eq!(to_devanagari_text("rang"), "रंग");
        assert_eq!(to_devanagari_text("namaste mera naam"), "नमस्ते मेरा नाम");

        let mut s = "kya ".to_owned();
        let n = s.chars().count();
        let next = convert_word_at_cursor(&mut s, n, None);
        assert!(next.is_some());
        assert_eq!(s, "क्या ");

        let mut skip = "OK ".to_owned();
        let m = skip.chars().count();
        assert!(convert_word_at_cursor(&mut skip, m, Some("OK")).is_none());
        assert_eq!(skip, "OK ");
    }
}
