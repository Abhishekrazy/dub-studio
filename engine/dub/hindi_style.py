"""Common-Hindi rewrite: swap bookish words for everyday ones."""
from __future__ import annotations

import re

# literary / Sanskritised -> everyday Hindi (what people actually say)
REPLACEMENTS: list[tuple[str, str]] = [
    ("सुनिश्चित करें", "ज़रूर करें"),
    ("सुनिश्चित करना", "पक्का करना"),
    ("सुनिश्चित कीजिए", "ज़रूर कीजिए"),
    ("चर्चा करना", "बात करना"),
    ("चर्चा करें", "बात करें"),
    ("चर्चा की", "बात की"),
    ("चर्चा", "बात"),
    ("वाह-", ""),
    ("अभी मेरे जीवन में कुछ कमी है", "अभी मेरी ज़िंदगी में कुछ कमी है"),
    ("शांत समय", "सुकून भरा वक़्त"),
    ("प्रतीक्षा", "इंतज़ार"),
    ("किंतु", "लेकिन"),
    ("परंतु", "लेकिन"),
    ("तथापि", "फिर भी"),
    ("अतः", "इसलिए"),
    ("अतएव", "इसलिए"),
    ("धन्यवाद", "शुक्रिया"),
    ("क्षमा करें", "सॉरी"),
    ("कृपया", "प्लीज़"),
    ("नमस्कार", "हैलो"),
    ("वस्तु", "चीज़"),
    ("भोजन", "खाना"),
    ("जल", "पानी"),
    ("मार्ग", "रास्ता"),
    ("समाप्त", "ख़त्म"),
    ("प्रारंभ", "शुरू"),
    ("उपयोग", "इस्तेमाल"),
    ("सहायता", "मदद"),
    ("आवश्यक", "ज़रूरी"),
    ("अवश्य", "ज़रूर"),
    ("संभव", "मुमकिन"),
    ("विशेष", "ख़ास"),
    ("अत्यंत", "बहुत"),
    ("अत्यधिक", "बहुत ज़्यादा"),
    ("स्मरण", "याद"),
    ("प्रसन्न", "ख़ुश"),
    ("दुःख", "दुख"),
    ("क्रोध", "ग़ुस्सा"),
    ("भय", "डर"),
    ("विद्यालय", "स्कूल"),
    ("गृह", "घर"),
    ("पुत्र", "बेटा"),
    ("पुत्री", "बेटी"),
    ("माता", "माँ"),
    ("पिता", "पापा"),
    ("मित्र", "दोस्त"),
    ("शत्रु", "दुश्मन"),
    ("युद्ध", "लड़ाई"),
    ("शीघ्र", "जल्दी"),
    ("धीरे-धीरे", "धीरे-धीरे"),
    ("पुनः", "फिर"),
    ("उत्तर", "जवाब"),
    ("प्रश्न", "सवाल"),
    ("आरंभ", "शुरू"),
    ("निरंतर", "लगातार"),
    ("विश्राम", "आराम"),
    ("सत्य", "सच"),
    ("असत्य", "झूठ"),
    ("प्रयास", "कोशिश"),
    ("सफलता", "कामयाबी"),
    ("असफल", "नाकाम"),
    ("स्वीकार", "मानना"),
    ("इच्छा", "चाह"),
    ("आवश्यकता", "ज़रूरत"),
    ("सूचना", "ख़बर"),
    ("परिस्थिति", "हालात"),
    ("अवसर", "मौक़ा"),
    ("निर्णय", "फ़ैसला"),
    ("विचार", "सोच"),
    ("आरक्षित", "बचा हुआ"),
    ("घृणा", "नफ़रत"),
    ("आश्चर्य", "हैरानी"),
    ("चिंता", "फ़िक्र"),
]

# a couple of set phrases that NLLB likes and nobody says out loud
PHRASES: list[tuple[str, str]] = [
    ("आप कैसे हैं", "कैसे हो"),
    ("आप कहाँ हैं", "कहाँ हो"),
    ("मैं ठीक हूँ", "मैं ठीक हूँ"),
    ("क्या आप", "क्या तुम"),
    ("आपको क्या चाहिए", "तुम्हें क्या चाहिए"),
]


def _apply(text: str, pairs: list[tuple[str, str]]) -> str:
    for old, new in pairs:
        if old and old != new and old in text:
            text = re.sub(rf"(?<![\u0900-\u097F]){re.escape(old)}(?![\u0900-\u097F])", new, text)
    return text


def colloquial(text: str) -> str:
    """Rewrite one Hindi line into everyday speech."""
    if not text:
        return text
    out = _apply(text, PHRASES)
    out = _apply(out, REPLACEMENTS)
    return out.strip()


def colloquial_batch(lines: list[str]) -> tuple[list[str], int]:
    changed = 0
    out = []
    for line in lines:
        new = colloquial(line)
        if new != line:
            changed += 1
        out.append(new)
    return out, changed


# words that only add length; dropping them keeps the meaning
FILLERS = [
    "बहुत ही ", "बिल्कुल ही ", "वास्तव में ", "असल में ", "सच में ", "यह सच है कि ",
    "मेरा मतलब है कि ", "आप जानते हैं कि ", "तुम जानते हो कि ", "मुझे लगता है कि ",
    "हमें यह करना है कि ", "इस बात को ", "उस बात को ", "थोड़ा सा ", "एक तरह से ",
    "कृपया ", "ज़रा ", "तो फिर ", "लेकिन फिर ", "और फिर ", "इसलिए ", "क्योंकि ",
]

SHORTEN = {
    "मुझे नहीं पता": "पता नहीं", "मुझे पता है": "पता है", "तुम कहाँ हो": "कहाँ हो",
    "आप कहाँ हैं": "कहाँ हैं", "मैं नहीं जानता": "नहीं पता", "मैं नहीं जानती": "नहीं पता",
    "क्या तुम": "तुम", "क्या आप": "आप", "हमें जाना है": "चलना है",
    "मैं तुमसे प्यार करता हूँ": "मैं तुमसे प्यार करता हूँ", "बहुत बहुत": "बहुत",
    "धन्यवाद": "शुक्रिया", "क्षमा करें": "सॉरी", "क्या हुआ": "क्या हुआ",
    "चलो चलते हैं": "चलो", "रुको ज़रा": "रुको", "सुनो ज़रा": "सुनो",
    "मेरे पास": "पास", "तुम्हारे पास": "तुम्हारे पास", "इस समय": "अभी",
    "उस समय": "तब", "किस कारण से": "क्यों", "किस लिए": "क्यों",
    "जल्दी से": "जल्दी", "फिर से": "फिर", "एक बार फिर": "फिर से",
}


def compress(text: str, level: int = 1) -> str:
    """Shorten a Hindi line without changing what it says.

    level 1 drops filler words, level 2 also applies the compact phrasings and
    trims trailing politeness. Used when the Hindi would have to be sped up to
    fit the original slot -- shorter words beat a faster voice.
    """
    if not text:
        return text
    out = text.strip()
    for old, new in SHORTEN.items():
        if old in out:
            out = out.replace(old, new)
    for filler in FILLERS:
        if filler in out:
            out = out.replace(filler, "")
    out = re.sub(r"\s{2,}", " ", out).strip()
    out = re.sub(r"^[,،\s]+", "", out)
    if level >= 2:
        out = re.sub(r"\b(कृपया|ज़रा|महोदय|श्रीमान)\b", "", out)
        out = re.sub(r"\s{2,}", " ", out).strip(" ,")
    return out or text
