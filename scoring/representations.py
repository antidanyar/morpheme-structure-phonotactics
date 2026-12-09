"""Exceptional-segment features and Turkish vowel underspecification."""

VOWELS = set("aeiouyɯøɛɔəæɑɪʊʌɜɚɝãõœɐ") | {"aɪ", "aʊ", "eɪ", "oʊ", "ɔɪ"}


def bare(token):
    """Remove transcription annotations when identifying a vowel's quality."""
    return token.lstrip("'ˌ").split("@")[0].replace("_F", "")


def exception_features(features, token, policy):
    """Apply an F policy, or remove voice from a marked consonant.

    _F identifies marked segment tokens. Under voice_under it contributes no
    +F feature; its segment identity nevertheless remains distinct in SF grams.
    """
    result = [feature for feature in features if feature not in ("+F", "-F")]
    marked = "_F" in token

    if policy == "binary":
        result.append("+F" if marked else "-F")
    elif policy == "priv_plus" and marked:
        result.append("+F")
    elif policy == "priv_minus" and not marked:
        result.append("-F")
    elif policy == "voice_under" and marked:
        result = [feature for feature in result if feature not in ("+voice", "-voice")]
    elif policy == "syll_under" and marked:
        result = [feature for feature in result if feature[1:] not in ("syll", "syllabic")]
    return tuple(result)


def compact_turkish_vowel(token):
    """Use one vowel inventory without redundant place/tense cues to backness."""
    sound = bare(token).replace(":", "")
    features = {
        "+syllabic", "-consonantal", "+sonorant", "+continuant",
        "+voice", "-nasal", "-boundary",
    }
    values = {
        "high": sound in "iyuɯɪʊ",
        "low": sound in "aɑæɐ",
        "back": sound in "aɑɔouʊɯʌəɐ",
        "round": sound in "ouɔʊyøœ",
    }
    for name, positive in values.items():
        sign = "+" if positive else "-"
        features.add(sign + name)
    if ":" in token:
        features.add("+long")
    return tuple(sorted(features))


def transform_turkish_ur(word, base_features, harmony, policy):
    """Return the transformed stem and its token-to-feature dictionary.

    full: retain BACK and ROUND on every vowel.
    back: delete BACK from all noninitial vowels (historical control).
    back_round: also delete ROUND from all noninitial vowels.
    disharmony_back: delete only BACK that matches the preceding vowel.
    disharmony_aware: also delete matching ROUND on later high vowels.

    Comparisons use ORIGINAL vowel values, not already underspecified tokens.
    """
    transformed = []
    inventory = {"#": base_features["#"]}
    previous_vowel = None

    for token in word:
        is_vowel = bare(token).replace(":", "") in VOWELS
        if is_vowel:
            original_features = compact_turkish_vowel(token)
            remove = set()
            if previous_vowel is not None:
                if harmony in ("back", "back_round"):
                    remove.add("back")
                if harmony == "back_round":
                    remove.add("round")

                if harmony in ("disharmony_back", "disharmony_aware"):
                    same_backness = ("+back" in original_features) == ("+back" in previous_vowel)
                    same_rounding = ("+round" in original_features) == ("+round" in previous_vowel)
                    if same_backness:
                        remove.add("back")
                    if harmony == "disharmony_aware" and "+high" in original_features and same_rounding:
                        remove.add("round")

            retained_features = [feature for feature in original_features if feature[1:] not in remove]
            previous_vowel = original_features
            # Segment identity in the Turkish stem grammar is the retained vowel bundle.
            identity = "V[" + ",".join(sorted(retained_features)) + "]"
            if "_F" in token:
                identity += "_F"
        else:
            retained_features = base_features[token]
            identity = token

        if token == "#":
            inventory[identity] = tuple(retained_features)
        else:
            inventory[identity] = exception_features(retained_features, token, policy)
        transformed.append(identity)

    return tuple(transformed), inventory
