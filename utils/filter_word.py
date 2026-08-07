import re


def filter_seg(result, threshold, filter_non_english=False):
    """Filter non-English characters by the text field of each segment
    
    Args:
        result: the return value of whisper transcribe
        threshold: confidence threshold (kept, but no longer used)
        filter_non_english: if True, filter out segments whose text field contains non-English characters
    """
    if threshold is None or "segments" not in result:
        return result

    def contains_non_english_chars(text: str) -> bool:
        """
        Check whether the text contains non-English characters (Chinese, Korean, Japanese, etc.)
        Allowed: English letters, digits, punctuation
        Not allowed: Chinese characters, Korean, Japanese kana, etc.
        """
        # Define a regex for non-English characters
        # Chinese characters: \u4e00-\u9fff
        # Japanese hiragana: \u3040-\u309f
        # Japanese katakana: \u30a0-\u30ff
        # Korean syllables: \uac00-\ud7af
        non_english_pattern = re.compile(
            r'[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\uac00-\ud7af]'
        )
        return bool(non_english_pattern.search(text))

    new_segments = []
    new_text_parts = []
    
    for seg in result["segments"]:
        seg_text = seg.get("text", "")
        
        # If filter_non_english is True, check whether the segment's text contains non-English characters
        if filter_non_english and contains_non_english_chars(seg_text):
            # If it contains non-English characters, skip this segment
            continue
        
        # If the text is empty, also skip
        if not seg_text.strip():
            continue
        
        # Keep this segment
        new_segments.append(seg)
        new_text_parts.append(seg_text)
    
    result = dict(result)
    result["segments"] = new_segments
    result["text"] = "".join(new_text_parts)
    return result