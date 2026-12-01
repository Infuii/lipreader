"""The fixed GRID vocabulary: 51 words in 6 categories.

Every GRID sentence is  command color preposition letter digit adverb,
e.g. "bin blue at f two now". Label ids are fixed here so every teammate
gets the same id for the same word.
"""

CATEGORIES = ["command", "color", "preposition", "letter", "digit", "adverb"]

WORDS_BY_CATEGORY = {
    "command": ["bin", "lay", "place", "set"],
    "color": ["blue", "green", "red", "white"],
    "preposition": ["at", "by", "in", "with"],
    "letter": list("abcdefghijklmnopqrstuvxyz"),  # GRID has no "w"
    "digit": ["zero", "one", "two", "three", "four",
              "five", "six", "seven", "eight", "nine"],
    "adverb": ["again", "now", "please", "soon"],
}

VOCAB = [w for c in CATEGORIES for w in WORDS_BY_CATEGORY[c]]   # 51 words
WORD_TO_ID = {w: i for i, w in enumerate(VOCAB)}
WORD_TO_CATEGORY = {w: c for c in CATEGORIES for w in WORDS_BY_CATEGORY[c]}

# Tokens in the .align files that are not words
NON_WORDS = {"sil", "sp"}

assert len(VOCAB) == 51
