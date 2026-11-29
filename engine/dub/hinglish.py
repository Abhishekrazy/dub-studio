"""Devanagari -> Latin (Hinglish) transliteration.

Good enough to read and to feed a phoneme-aware TTS: a dictionary covers the
most frequent spoken words, and a rule-based mapper handles everything else.
"""
from __future__ import annotations

import re

# very common words, spelled the way people actually type them
WORDS = {
    "क्या": "kya", "में": "mein", "तुम्हारी": "tumhari", "बदलो": "badlo", "कहानी": "kahani", "मैं": "main", "मुझे": "mujhe", "मुझको": "mujhko", "हम": "hum",
    "हमें": "humein", "तुम": "tum", "तुम्हें": "tumhe", "आप": "aap", "आपको": "aapko",
    "वह": "wo", "वो": "wo", "यह": "ye", "ये": "ye", "उस": "us", "इस": "is",
    "है": "hai", "हैं": "hain", "था": "tha", "थी": "thi", "थे": "the", "हूँ": "hoon",
    "हो": "ho", "होगा": "hoga", "होगी": "hogi", "होंगे": "honge", "हुआ": "hua",
    "हुई": "hui", "हुए": "hue", "नहीं": "nahi", "नही": "nahi", "हाँ": "haan",
    "हां": "haan", "और": "aur", "या": "ya", "लेकिन": "lekin", "पर": "par",
    "क्यों": "kyun", "क्योंकि": "kyunki", "कहाँ": "kahan", "कब": "kab", "कैसे": "kaise",
    "कौन": "kaun", "कर": "kar", "करो": "karo", "करना": "karna", "करता": "karta",
    "करती": "karti", "करते": "karte", "किया": "kiya", "किए": "kiye", "दिया": "diya",
    "देना": "dena", "दो": "do", "लो": "lo", "लेना": "lena", "जा": "ja",
    "जाओ": "jao", "जाना": "jana", "आ": "aa", "आओ": "aao", "आना": "aana",
    "आया": "aaya", "आई": "aayi", "गया": "gaya", "गई": "gayi", "गए": "gaye",
    "बहुत": "bahut", "थोड़ा": "thoda", "अच्छा": "achha", "अच्छी": "achhi",
    "बुरा": "bura", "यहाँ": "yahan", "वहाँ": "wahan", "अब": "ab", "फिर": "phir",
    "पहले": "pehle", "बाद": "baad", "साथ": "saath", "बिना": "bina", "लिए": "liye",
    "मदद": "madad", "इंतज़ार": "intezaar", "शुक्रिया": "shukriya", "सॉरी": "sorry",
    "प्लीज़": "please", "हैलो": "hello", "ठीक": "theek", "सच": "sach", "झूठ": "jhooth",
    "दोस्त": "dost", "दुश्मन": "dushman", "घर": "ghar", "पानी": "paani",
    "खाना": "khana", "रास्ता": "raasta", "स्कूल": "school", "माँ": "maa",
    "पापा": "papa", "बेटा": "beta", "बेटी": "beti", "भाई": "bhai", "बहन": "behen",
    "लड़का": "ladka", "लड़की": "ladki", "आदमी": "aadmi", "औरत": "aurat",
    "बात": "baat", "बातें": "baatein", "काम": "kaam", "समय": "samay", "दिन": "din",
    "रात": "raat", "सुबह": "subah", "शाम": "shaam", "हाथ": "haath", "आँख": "aankh",
    "दिल": "dil", "सिर": "sar", "जिंदा": "zinda", "मर": "mar", "मौत": "maut",
    "जल्दी": "jaldi", "देर": "der", "ज़रूरी": "zaroori", "ज़रूरत": "zaroorat",
    "मुमकिन": "mumkin", "ख़त्म": "khatam", "शुरू": "shuru", "इस्तेमाल": "istemal",
    "कोशिश": "koshish", "फ़ैसला": "faisla", "सवाल": "sawaal", "जवाब": "jawaab",
    "ख़बर": "khabar", "हालात": "halaat", "मौक़ा": "mauka", "फ़िक्र": "fikr",
    "हैरानी": "hairani", "ग़ुस्सा": "gussa", "डर": "dar", "ख़ुश": "khush",
    "नफ़रत": "nafrat", "प्यार": "pyaar", "कोई": "koi", "कुछ": "kuch", "सब": "sab",
    "सबको": "sabko", "अभी": "abhi", "यही": "yahi", "वही": "wahi", "बहन": "behen",
    "जानते": "jaante", "जानता": "jaanta", "पता": "pata", "चाहिए": "chahiye",
    "चाहता": "chahta", "चाहती": "chahti", "सकता": "sakta", "सकती": "sakti",
    "रहा": "raha", "रही": "rahi", "रहे": "rahe", "हमला": "hamla", "बच": "bach",
    "भाग": "bhaag", "रुको": "ruko", "चलो": "chalo", "आओ": "aao", "देखो": "dekho",
    "तुरंत": "turant", "लगता": "lagta", "लगती": "lagti", "लगत": "lagat", "हमारा": "hamara", "हमारी": "hamari", "पीछे": "peeche", "पीछा": "peecha", "ज़रूरत": "zaroorat", "जरूरत": "zaroorat", "भागना": "bhagna", "भागो": "bhago", "भाग": "bhaag", "चुप": "chup", "रहो": "raho", "बस": "bas", "मेरे": "mere", "तेरे": "tere", "यहाँ": "yahan", "कहाँ": "kahan", "अभी": "abhi", "फिर": "phir",
    "सुनो": "suno", "बोलो": "bolo", "मत": "mat", "मतलब": "matlab", "नाम": "naam",
}

_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h", "ळ": "l", "क़": "q",
    "ख़": "kh", "ग़": "g", "ज़": "z", "ड़": "r", "ढ़": "rh", "फ़": "f",
}
_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऍ": "e", "ऑ": "o",
}
_MATRAS = {
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri", "े": "e",
    "ै": "ai", "ो": "o", "ौ": "au", "ॅ": "e", "ॉ": "o", "ं": "n", "ँ": "n",
    "ः": "h", "्": "", "़": "",
}
_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def _transliterate_word(word: str) -> str:
    if word in WORDS:
        return WORDS[word]
    out: list[str] = []
    chars = list(word)
    i = 0
    while i < len(chars):
        ch = chars[i]
        nxt = chars[i + 1] if i + 1 < len(chars) else ""
        if ch in _CONSONANTS:
            out.append(_CONSONANTS[ch])
            if nxt in _MATRAS:
                out.append(_MATRAS[nxt])
                i += 2
                continue
            if nxt == "\u094d":          # virama: no inherent vowel
                i += 2
                continue
            if nxt and nxt not in _VOWELS and nxt not in " .,!?;:-":
                out.append("a")           # inherent schwa before another consonant
            i += 1
            continue
        if ch in _VOWELS:
            out.append(_VOWELS[ch])
        elif ch in _MATRAS:
            out.append(_MATRAS[ch])
        elif ch in _DIGITS:
            out.append(ch)
        elif ch.strip():
            out.append(ch)
        else:
            out.append(ch)
        i += 1
    text = "".join(out)
    if len(text) > 3 and text.endswith("a"):
        text = text[:-1]                  # word-final schwa is silent in Hindi
    return text


def to_hinglish(text: str) -> str:
    """Romanise Devanagari Hindi into readable Hinglish."""
    if not text:
        return text
    out = str(text).translate(_DIGITS).replace("\u0964", ".").replace("\u0965", ".")
    return re.sub(r"[\u0900-\u0963\u0966-\u097F]+",
                  lambda m: _transliterate_word(m.group(0)), out)


def hinglish_batch(lines: list[str]) -> tuple[list[str], int]:
    changed = 0
    out = []
    for line in lines:
        new = to_hinglish(line)
        if new != line:
            changed += 1
        out.append(new)
    return out, changed
