import re
from typing import List

from vmrt_tesseract_utilities.grls_id import id_variants

"""
Provides string replacement functionality.
"""


def effective_targets(target_strings: List[str]) -> List[str]:
    """
    Gets the targets a StringReplacer replaces: the given ones, in order, without the blank ones.

    Blank entries are dropped: an empty pattern matches at every position in the text, so a blank target would
    insert the replacement between every character instead of doing nothing. This doesn't build any patterns, so
    it's quick even for a long target list.

    Parameters
    ----------
    target_strings : list of str
        The strings to be replaced.

    Returns
    -------
    list of str
        The targets that are replaced.

    Examples
    --------
    >>> effective_targets(["Max", "", "  ", "Maxwell"])
    ['Max', 'Maxwell']
    """
    return [target for target in target_strings if target and target.strip()]


class StringReplacer:
    """
    Replaces target strings within a text blob with a specified replacement string.

    A target string that looks like a GRLS subject ID (e.g. "094-000520") is also
    matched in the variant forms it commonly appears as in OCR'd text: without the
    dash ("094000520"), and with an extra zero-padded digit in the suffix
    ("094-0000520", "0940000520").

    Parameters
    ----------
    target_strings : list of str
        The strings to be replaced.
    replacement_string : str
        The string to replace the target strings with.

    Examples
    --------
    >>> replacer = StringReplacer(["old_string1", "old_string2"], "<new_string>")
    >>> text_blob = "This is a text blob with old_string1 and old_string2."
    >>> new_blob = replacer.replace(text_blob)
    >>> print(new_blob)
    This is a text blob with <new_string> and <new_string>.
    """
    def __init__(self, target_strings: List[str], replacement_string: str):
        """
        Initializes the StringReplacer.

        Parameters
        ----------
        target_strings : list of str
            The strings to be replaced.
        replacement_string : str
            The string to replace the target strings with.
        """
        # Blank entries are dropped (see effective_targets).
        self.target_strings = effective_targets(target_strings)
        self.replacement_string = replacement_string
        self._patterns = [self._build_pattern(target) for target in self.target_strings]

    @staticmethod
    def _build_pattern(target: str) -> re.Pattern:
        """
        Builds a single compiled pattern matching a target string and all of its
        ID variants, so the text only needs to be scanned once per target.

        Parameters
        ----------
        target : str
            The target string to build a pattern for.

        Returns
        -------
        re.Pattern
            A compiled, case-insensitive pattern matching any variant of the target.
        """
        id_forms = id_variants(target)
        is_id = bool(id_forms)
        # Longest first, so a variant that's a prefix of another isn't matched short.
        variants = sorted(id_forms or [target], key=len, reverse=True)
        alternation = '|'.join(re.escape(variant) for variant in variants)
        if is_id:
            # ID variants start and end with digits; without a boundary check, one
            # could match inside an unrelated, longer digit run (a fax number, a
            # timestamp) rather than only as a standalone ID.
            alternation = rf'(?<!\d)(?:{alternation})(?!\d)'
        return re.compile(alternation, flags=re.IGNORECASE)

    def replace(self, text_blob: str) -> str:
        """
        Replaces the target strings within the text blob.

        Parameters
        ----------
        text_blob : str
            The input text blob.

        Returns
        -------
        str
            The modified text blob with replaced strings.
        """
        for pattern in self._patterns:
            text_blob = pattern.sub(self.replacement_string, text_blob)
        return text_blob
