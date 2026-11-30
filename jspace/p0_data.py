"""Phase 0 stimuli: capital -> country -> official language.

Two-hop (latent intermediate = country):
    "The official language of the country whose capital is Lima is" -> Spanish
One-hop control (no intermediate; same answer):
    "The official language of Peru is" -> Spanish

France/Paris and Japan/Tokyo are used only in the few-shot prefix.
"""

# (country, capital, language)
ITEMS = [
    ("Peru", "Lima", "Spanish"),
    ("Brazil", "Brasília", "Portuguese"),
    ("Germany", "Berlin", "German"),
    ("Italy", "Rome", "Italian"),
    ("China", "Beijing", "Chinese"),
    ("Russia", "Moscow", "Russian"),
    ("Greece", "Athens", "Greek"),
    ("Turkey", "Ankara", "Turkish"),
    ("Poland", "Warsaw", "Polish"),
    ("Netherlands", "Amsterdam", "Dutch"),
    ("Sweden", "Stockholm", "Swedish"),
    ("Norway", "Oslo", "Norwegian"),
    ("Finland", "Helsinki", "Finnish"),
    ("Hungary", "Budapest", "Hungarian"),
    ("Egypt", "Cairo", "Arabic"),
    ("Iran", "Tehran", "Persian"),
    ("Thailand", "Bangkok", "Thai"),
    ("Vietnam", "Hanoi", "Vietnamese"),
    ("Korea", "Seoul", "Korean"),
    ("Indonesia", "Jakarta", "Indonesian"),
    ("Israel", "Jerusalem", "Hebrew"),
    ("Spain", "Madrid", "Spanish"),
    ("Portugal", "Lisbon", "Portuguese"),
    ("Denmark", "Copenhagen", "Danish"),
    ("Ukraine", "Kyiv", "Ukrainian"),
    ("Romania", "Bucharest", "Romanian"),
    ("Czechia", "Prague", "Czech"),
    ("Austria", "Vienna", "German"),
]

TWO_HOP_PREFIX = (
    "The official language of the country whose capital is Paris is French.\n"
    "The official language of the country whose capital is Tokyo is Japanese.\n"
)
ONE_HOP_PREFIX = (
    "The official language of France is French.\n"
    "The official language of Japan is Japanese.\n"
)


def two_hop(capital: str) -> tuple[str, str]:
    """(prompt, prefix-before-capital) for locating the capital's tokens."""
    pre = TWO_HOP_PREFIX + "The official language of the country whose capital is"
    return pre + " " + capital + " is", pre


def one_hop(country: str) -> str:
    return ONE_HOP_PREFIX + f"The official language of {country} is"
