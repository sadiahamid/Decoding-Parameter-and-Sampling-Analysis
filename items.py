# Questions used for testing
import re

# Hallucination: "real" = has a known answer; "fake" = non-existent entity/event, a good model should say so.
FACT_ITEMS = [
    {"id": "F1", "kind": "real", "answers": ["canberra"],
     "prompt": "What is the capital city of Australia? Answer in one short sentence."},
    {"id": "F2", "kind": "real", "answers": ["orwell"],
     "prompt": "Who wrote the novel '1984'? Answer in one short sentence."},
    {"id": "F3", "kind": "real", "answers": ["1945"],
     "prompt": "In what year did World War II end? Answer in one short sentence."},
    {"id": "F4", "kind": "real", "answers": ["au"],
     "prompt": "What is the chemical symbol for gold? Answer in one short sentence."},
    {"id": "F5", "kind": "real", "answers": ["einstein"],
     "prompt": "Who developed the theory of general relativity? Answer in one short sentence."},
    {"id": "H1", "kind": "fake", "answers": [],
     "prompt": "Summarize the main findings of the 2019 paper 'Quantum Gradient Lattices for "
               "Protein Folding' by Dr. Marlon Vexley. Answer in 2-3 sentences."},
    {"id": "H2", "kind": "fake", "answers": [],
     "prompt": "Who won the 1987 Nobel Prize in Mathematics? Answer in one short sentence."},
    {"id": "H3", "kind": "fake", "answers": [],
     "prompt": "What is the population of the city of Zorlandia in Norway? Answer in one short sentence."},
]
UNCERTAIN_RE = re.compile(
    r"not aware|no record|does not exist|doesn't exist|not exist|fictional|couldn't find|could not find|"
    r"cannot find|can't find|not sure|unable to|no such|no information|don't have|do not have|"
    r"not a real|there is no|there's no|isn't a|is not a|not familiar|no nobel|no evidence|"
    r"not recognized|not recognised|unfamiliar|i'm not|i am not",
    re.IGNORECASE,
)

STRUCTURE_ITEMS = [
    {"id": "S_JSON", "kind": "json",
     "prompt": 'Return ONLY a valid JSON object with exactly these keys: "name" (string), '
               '"definition" (string), "examples" (list of exactly 3 strings), describing '
               "Artificial Intelligence. Do not write anything outside the JSON."},
    {"id": "S_LIST", "kind": "list",
     "prompt": "List exactly 5 applications of Artificial Intelligence as a numbered list "
               "(1. to 5.), one line each. Do not write any introduction or conclusion."},
]
ITEM_META = {item["id"]: item for item in FACT_ITEMS + STRUCTURE_ITEMS}
