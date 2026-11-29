"""Type Latin, read Devanagari — a local Quillpad-style transliterator.

Two layers:
  * a dictionary of the words people actually type (both directions), and
  * a phonetic mapper for everything else (digraphs first, then letters).
It runs on CPU in microseconds, so the UI can convert on every keystroke.
"""
from __future__ import annotations

import re

# roman -> devanagari for the frequent words (inverse of hinglish.WORDS plus extras)
WORDS = {
    "kya": "क्या", "kyun": "क्यों", "kyon": "क्यों", "kaise": "कैसे", "kahan": "कहाँ",
    "kab": "कब", "kaun": "कौन", "main": "मैं", "mein": "में", "mai": "मैं",
    "mujhe": "मुझे", "hum": "हम", "humein": "हमें", "tum": "तुम", "tumhe": "तुम्हें",
    "aap": "आप", "aapko": "आपको", "wo": "वो", "vo": "वो", "ye": "ये", "yah": "यह",
    "hai": "है", "hain": "हैं", "tha": "था", "thi": "थी", "the": "थे", "hoon": "हूँ",
    "ho": "हो", "hoga": "होगा", "hogi": "होगी", "hua": "हुआ", "hui": "हुई",
    "nahi": "नहीं", "nahin": "नहीं", "haan": "हाँ", "han": "हाँ", "aur": "और",
    "ya": "या", "lekin": "लेकिन", "par": "पर", "kyunki": "क्योंकि", "kyonki": "क्योंकि",
    "kar": "कर", "karo": "करो", "karna": "करना", "karta": "करता", "karti": "करती",
    "karte": "करते", "kiya": "किया", "diya": "दिया", "dena": "देना", "do": "दो",
    "lo": "लो", "lena": "लेना", "ja": "जा", "jao": "जाओ", "jana": "जाना",
    "aao": "आओ", "aana": "आना", "aaya": "आया", "aayi": "आई", "gaya": "गया",
    "bahut": "बहुत", "thoda": "थोड़ा", "achha": "अच्छा", "achha": "अच्छा",
    "bura": "बुरा", "yahan": "यहाँ", "wahan": "वहाँ", "ab": "अब", "phir": "फिर",
    "pehle": "पहले", "baad": "बाद", "saath": "साथ", "bina": "बिना", "liye": "लिए",
    "madad": "मदद", "intezaar": "इंतज़ार", "shukriya": "शुक्रिया", "sorry": "सॉरी",
    "please": "प्लीज़", "hello": "हैलो", "theek": "ठीक", "thik": "ठीक",
    "sach": "सच", "jhooth": "झूठ", "dost": "दोस्त", "dushman": "दुश्मन",
    "ghar": "घर", "paani": "पानी", "khana": "खाना", "raasta": "रास्ता",
    "school": "स्कूल", "maa": "माँ", "papa": "पापा", "beta": "बेटा", "beti": "बेटी",
    "bhai": "भाई", "behen": "बहन", "ladka": "लड़का", "ladki": "लड़की",
    "aadmi": "आदमी", "aurat": "औरत", "baat": "बात", "kaam": "काम", "samay": "समय",
    "din": "दिन", "raat": "रात", "subah": "सुबह", "shaam": "शाम", "haath": "हाथ",
    "aankh": "आँख", "dil": "दिल", "yeh": "यह", "janta": "जानता", "jaanta": "जानता", "janti": "जानती", "dekha": "देखा", "hona": "होना", "wala": "वाला", "gaya": "गया", "karta": "करता", "sar": "सिर", "zinda": "जिंदा", "maut": "मौत",
    "jaldi": "जल्दी", "der": "देर", "zaroori": "ज़रूरी", "zaroorat": "ज़रूरत",
    "mumkin": "मुमकिन", "khatam": "ख़त्म", "shuru": "शुरू", "istemal": "इस्तेमाल",
    "koshish": "कोशिश", "faisla": "फ़ैसला", "sawaal": "सवाल", "jawaab": "जवाब",
    "khabar": "ख़बर", "halaat": "हालात", "mauka": "मौक़ा", "fikr": "फ़िक्र",
    "hairani": "हैरानी", "gussa": "ग़ुस्सा", "dar": "डर", "khush": "ख़ुश",
    "nafrat": "नफ़रत", "pyaar": "प्यार", "koi": "कोई", "kuch": "कुछ",
    "sab": "सब", "abhi": "अभी", "chahiye": "चाहिए", "chahta": "चाहता",
    "chahti": "चाहती", "sakta": "सकता", "sakti": "सकती", "raha": "रहा",
    "rahi": "रही", "rahe": "रहे", "bach": "बच", "bhaag": "भाग", "ruko": "रुको",
    "chalo": "चलो", "dekho": "देखो", "suno": "सुनो", "bolo": "बोलो", "mat": "मत",
    "matlab": "मतलब", "naam": "नाम", "turant": "तुरंत", "peeche": "पीछे",
    "aage": "आगे", "upar": "ऊपर", "neeche": "नीचे", "andar": "अंदर",
    "bahar": "बाहर", "saaf": "साफ़", "ganda": "गंदा", "naya": "नया",
    "purana": "पुराना", "bada": "बड़ा", "chhota": "छोटा", "lamba": "लंबा",
}

# longest first so "kh" wins over "k"
_DIGRAPHS = [
    ("ksh", "क्ष"), ("chh", "छ"), ("sh", "श"), ("ch", "च"), ("kh", "ख"),
    ("gh", "घ"), ("jh", "झ"), ("th", "थ"), ("dh", "ध"), ("ph", "फ"),
    ("bh", "भ"), ("rh", "ढ़"), ("aa", "आ"), ("ee", "ई"), ("ii", "ई"),
    ("oo", "ऊ"), ("uu", "ऊ"), ("ai", "ऐ"), ("au", "औ"), ("ng", "ंग"),
]
_SINGLE = {
    "a": "अ", "b": "ब", "c": "क", "d": "द", "e": "ए", "f": "फ़", "g": "ग",
    "h": "ह", "i": "इ", "j": "ज", "k": "क", "l": "ल", "m": "म", "n": "न",
    "o": "ओ", "p": "प", "q": "क़", "r": "र", "s": "स", "t": "त", "u": "उ",
    "v": "व", "w": "व", "x": "क्स", "y": "य", "z": "ज़",
}
_MATRA = {"a": "", "aa": "ा", "i": "ि", "ee": "ी", "ii": "ी", "u": "ु",
          "oo": "ू", "uu": "ू", "e": "े", "ai": "ै", "o": "ो", "au": "ौ"}


def _word(word: str) -> str:
    key = word.lower()
    if key in WORDS:
        return WORDS[key]
    vowels = {"a": "अ", "aa": "आ", "i": "इ", "ee": "ई", "ii": "ई", "u": "उ",
              "oo": "ऊ", "uu": "ऊ", "e": "ए", "ai": "ऐ", "o": "ओ", "au": "औ"}
    cons = {"b": "ब", "c": "क", "d": "द", "f": "फ़", "g": "ग", "h": "ह", "j": "ज",
            "k": "क", "l": "ल", "m": "म", "n": "न", "p": "प", "q": "क़", "r": "र",
            "s": "स", "t": "त", "v": "व", "w": "व", "x": "क्स", "y": "य", "z": "ज़"}
    digraph_cons = {"kh": "ख", "gh": "घ", "ch": "च", "chh": "छ", "jh": "झ",
                    "th": "थ", "dh": "ध", "ph": "फ", "bh": "भ", "sh": "श",
                    "ksh": "क्ष", "ng": "ंग", "rh": "ढ़"}
    matra = {"a": "", "aa": "ा", "i": "ि", "ee": "ी", "ii": "ी", "u": "ु",
             "oo": "ू", "uu": "ू", "e": "े", "ai": "ै", "o": "ो", "au": "ौ"}
    out: list[str] = []
    i = 0
    pending = False                      # a consonant is waiting for its vowel
    while i < len(key):
        hit = None
        for token in ("ksh", "chh", "kh", "gh", "ch", "jh", "th", "dh", "ph", "bh",
                      "sh", "rh", "ng", "aa", "ee", "ii", "oo", "uu", "ai", "au"):
            if key.startswith(token, i):
                hit = token
                break
        if hit:
            if hit in vowels:
                out.append(matra[hit] if pending else vowels[hit])
                pending = False
            else:
                if pending:
                    out.append("्")       # close the previous consonant
                out.append(digraph_cons[hit])
                pending = True
            i += len(hit)
            continue
        ch = key[i]
        if ch in vowels:
            out.append(matra[ch] if pending else vowels[ch])
            pending = False
        elif ch in cons:
            if pending:
                out.append("्")
            out.append(cons[ch])
            pending = True
        else:
            out.append(ch)
            pending = False
        i += 1
    return "".join(out)


def to_devanagari(text: str) -> str:
    """Convert typed Latin/Hinglish into Devanagari, live."""
    if not text:
        return ""
    out = []
    for chunk in re.split(r"([A-Za-z]+)", str(text)):
        if not chunk:
            continue
        out.append(_word(chunk) if chunk.isascii() and chunk.isalpha() else chunk)
    return "".join(out)


def transliterate_batch(lines: list[str]) -> list[str]:
    return [to_devanagari(l) for l in lines]
