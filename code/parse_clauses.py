import spacy
import re

nlp = spacy.load("en_core_web_sm")

# Dependency labels that introduce independent clauses
CLAUSE_DEPS = {
    "ROOT",      # main clause
    "ccomp",     # clausal complement
    "xcomp",     # open clausal complement
    "advcl",     # adverbial clause
    "relcl",     # relative clause
    "acl",       # clausal modifier
}

VERB_POS = {"VERB", "AUX"}


def is_clause_head(t):
    # Main or subordinate clauses based on dependency + POS
    if t.pos_ in VERB_POS:
        if t.dep_ in CLAUSE_DEPS or t.dep_ == "ROOT":
            return True
        # Coordinated predicate: “..., and C must be third …”
        if t.dep_ == "conj":
            # Only treat as clause head if it's a verb head, not noun coordination
            if t.head.pos_ in VERB_POS:
                return True
    return False


def extract_clause_span(token):
    """
    Extract the subtree of the clause head, but keep nearby discourse markers
    (e.g., 'so', 'but', 'therefore') *before* the verb if they syntactically
    attach to it or are adjacent tokens.
    """
    # Core clause tokens = verb’s subtree (minus embedded clause subtrees)
    clause_tokens = set(token.subtree)

    # Remove embedded clause subtrees
    for child in token.children:
        if is_clause_head(child) and child != token:
            embedded = set(child.subtree)
            clause_tokens -= embedded

    # Expand leftwards to include discourse markers (ADV, CCONJ)
    # This handles: "So, A is left of B" or "But C must be third"
    i = token.i - 1
    while i >= 0:
        tok = token.doc[i]
        if tok.dep_ in ("advmod", "cc") or tok.pos_ in ("ADV", "CCONJ"):
            # Include it if adjacent
            clause_tokens.add(tok)
            i -= 1
        else:
            break

    # Sort by linear order
    clause_tokens = sorted(clause_tokens, key=lambda x: x.i)
    return " ".join(t.text for t in clause_tokens).strip()


def segment_into_clauses(text):
    doc = nlp(text)
    clauses = []

    for tok in doc:
        if is_clause_head(tok):
            span = extract_clause_span(tok)
            if span:
                check = True
                for clause in clauses:
                    if span in clause:
                        check = False
                if check:
                    clauses.append(span)
                
    # print(clauses)

    return clauses


# ---------------- Example ----------------

# example = """
# Okay, so A is left of B and C cannot be next to A.
# But if A is first then C must be third, which violates the rule.
# Therefore, B must be in the last position.
# """

# example = example.replace("\n"," ")
# segments = segment_into_clauses(example)

# for s in segments:
#     print(s)