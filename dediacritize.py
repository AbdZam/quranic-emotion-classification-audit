"""Arabic dediacritization used for every AraBERTv02 / CAMeLBERT-CA / SVM-dediac result in the paper.

Removes Arabic tashkeel and Quranic annotation marks; base letters are never touched:
    U+064B-U+065F  fathatan ... wavy hamza below (harakat, shadda, sukun, maddah/hamza marks)
    U+0670         superscript alef
    U+06D6-U+06DC  small high ligatures / pause marks (sala, qala, meem initial, lam-alef, jeem, three dots, seen)
    U+06DF-U+06E4  small high rounded zero ... small high madda
    U+06E7-U+06E8  small high yeh, small high noon
    U+06EA-U+06ED  empty centre low stop ... small low meem
Not removed: U+06DD (end of ayah), U+06DE (rub el hizb), U+06E5/U+06E6 (small waw/yeh, letters),
U+06E9 (place of sajdah), U+0640 (tatweel).

Usage:  from dediacritize import dediacritize
        python dediacritize.py            # prints the removed code points (self-check)
"""
import re
import unicodedata

DIACRITIC_PATTERN = re.compile(
    "[\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E4\u06E7-\u06E8\u06EA-\u06ED]"
)
RANGES = [(0x064B, 0x065F), (0x0670, 0x0670), (0x06D6, 0x06DC), (0x06DF, 0x06E4), (0x06E7, 0x06E8), (0x06EA, 0x06ED)]


def dediacritize(text):
    return DIACRITIC_PATTERN.sub('', str(text))


if __name__ == "__main__":
    removed = [cp for lo, hi in RANGES for cp in range(lo, hi + 1)]
    for cp in removed:
        assert dediacritize(chr(cp)) == "", hex(cp)
        print(f"U+{cp:04X}  {unicodedata.name(chr(cp), '?')}")
    kept = [cp for cp in range(0x0600, 0x0700) if cp not in removed]
    assert all(dediacritize(chr(cp)) == chr(cp) for cp in kept)
    print(f"{len(removed)} code points removed; all other U+0600-U+06FF code points kept.")
