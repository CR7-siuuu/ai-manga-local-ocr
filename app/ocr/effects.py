"""Conservative effect recognition for direct companion clients."""

import re
import unicodedata


def _words(text: str):
    return frozenset(text.split())


# Use only standalone lettering. Keep ambiguous UI verbs and expressions
# in the client where the screenshot/balloon context is also available.
_SOUNDS = _words(
    """
bang bam kaboom boom pow wham slam thud thwack thump smack crack crash
smash splat splash whoosh woosh swish swoosh whizz vroom clang clank clink
clatter clack clunk kerplunk krak pop snap zap rumble rattle bzz beep
fwoosh clickclack ratatat ratattat boing thoom whack skreech flipflap
ドン ドカン ドゴン ガシャ ガシャン ガタン ガチャ ガラガラ ズドン シュッ
ゴッ パッ ザッ ザワザワ ドキ キラキラ ピカ ポン ドクン バン バタン キュッ
ヒュン ガツン ズシン バサ ガシ ギュ コツコツ ゴトン ガタ カチ バサバサ
쿵 쾅 콰앙 와장창 우당탕 두근 찰칵 덜컹 딸깍 철컥 탕 휙 휘익 펑 끼익
와르르 우르릉 털썩 후다닥 파바박 번쩍 촤악 콰당 바스락 부스럭 쿵쾅
砰 轰 轟 轰隆 轟隆 轰隆隆 哗啦 哗啦啦 嘩啦 嘭 啪 嗖 咔嚓 咚
噼里啪啦 嘎吱 哐当 叮咚 滴答 咯吱
"""
)
_SHORT = _words(
    """
go hi no ok yes hey run why who sir now you us it we me i out the to my up
day end see bye let old job mom dad one two key red way pay new stop help wait
行け 待て 待って 入口 出口 助けて 走れ 危ない 逃げろ 何 早く 注意 小心
快走 放开我 来吧 走吧 等等 谢谢 가자 잠깐 빨리 도와줘 조심해 왜 네 응
"""
)


def direct_hint(text: str, confidence: float) -> bool | None:
    """Return None when visual/script evidence still has to decide."""
    raw = unicodedata.normalize("NFKC", text).casefold().strip()
    if "?" in raw or "؟" in raw:
        return False
    if not raw or len(raw) > 64:
        return None
    word = "".join(c for c in raw if c.isalnum())
    if not word:
        return None
    if word in _SHORT or (
        confidence >= 0.62
        and re.fullmatch(r"(?:\d{1,4}[年月日/:.-])+\d{0,4}|[年月日]\d{1,2}[月日]", raw)
    ):
        return False
    kana = "".join(chr(ord(c) + 96) if "ぁ" <= c <= "ゖ" else c for c in word)
    stem = re.sub(r"([a-z])\1{2,}", r"\1\1", kana.replace("ー", ""))
    if stem in _SOUNDS or stem.rstrip("ッ") in _SOUNDS:
        return True
    repeated = re.fullmatch(r"(.{1,10}?)\1+", stem)
    if repeated and (repeated[1] in _SOUNDS or repeated[1] in "ドゴズガバザジ"):
        return True
    if re.fullmatch(
        r"(?:ka)?bo+m+|wh?o+sh+|[ジピ]リ{2,}|プル{2,}|ゴ+ッ|[キギ]ィ+|콰+앙+|끼이+익|轰+隆+", stem
    ):
        return True
    if confidence >= 0.67 and re.search(r"[\u3400-\u9fff][ぁ-ゖ]|[ぁ-ゖ][\u3400-\u9fff]", word):
        return False
    return None
