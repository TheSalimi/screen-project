"""Detect FUT screens and read the selected controls from an image."""

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from vision_ocr import WindowsOCR


SIZE = (1280, 720)
MAIN_TABS = {
    "Featured": (194, 47, 265, 70), "Play": (287, 47, 326, 70),
    "Objectives": (348, 47, 432, 70), "Club": (452, 47, 494, 70),
    "SBC": (515, 47, 553, 70), "Transfers": (575, 47, 650, 70),
    "Store": (671, 47, 716, 70), "Settings": (740, 47, 812, 70),
}
TRANSFER_TABS = {
    "Transfer Market": (301, 47, 433, 70),
    "Transfer List": (447, 47, 540, 70),
    "Transfer Targets": (565, 47, 699, 70),
}
FILTER_TILES = {
    "Name": (67, 178, 356, 399), "Rarity": (354, 178, 644, 399),
    "Position": (641, 178, 932, 399), "PlayStyles": (928, 178, 1212, 292),
    "Chemistry Style": (928, 289, 1212, 398), "Pricing": (67, 393, 356, 614),
    "Country/Region": (354, 393, 644, 614), "League": (641, 393, 932, 614),
    "Club": (928, 393, 1212, 614),
}
PRICE_ROWS = {
    "Min. Price": ("min_price", 461), "Max. Price": ("max_price", 501),
    "Min. Buy Now": ("min_buy_now", 541), "Max. Buy Now": ("max_buy_now", 582),
}
BID_OPTIONS = ["Bid", "Buy Now", "Add to Transfer Targets", "Compare Price"]
CARD_STATS = ("pac", "sho", "pas", "dri", "def", "phy")


def viewport(image, box=None):
    """Normalize a full-game frame or a desktop capture from this project's browser layout."""
    w, h = image.size
    if box is None and h / w > 0.62:
        height = round(w * 9 / 16)
        top = round((h - height) * 0.63)
        box = (0, top, w, top + height)
    if box is not None:
        image = image.crop(box)
    return image.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS)


def joined(words):
    return " ".join(word.text for word in sorted(words, key=lambda word: word.x))


def word_lines(words, gap=15):
    lines = []
    for word in sorted(words, key=lambda word: word.center[1]):
        if not lines or word.center[1] - lines[-1][0].center[1] > gap:
            lines.append([])
        lines[-1].append(word)
    return lines


def grouped_lines(words, gap=15):
    return [joined(line) for line in word_lines(words, gap)]


def integer(text):
    text = re.sub(r"[Oo]", "0", text)
    match = re.search(r"\d[\d,]*", text)
    return int(match.group().replace(",", "")) if match else None


def cleaned(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


class Frame:
    def __init__(self, source, ocr, viewport_box=None):
        self.image = viewport(source, viewport_box)
        self.ocr = ocr
        self.words = ocr.read(self.image)
        self.rgb = np.asarray(self.image)
        self.gray = np.asarray(self.image.convert("L"), dtype=np.float32)

    def words_in(self, box):
        x1, y1, x2, y2 = box
        return [w for w in self.words if x1 <= w.center[0] < x2 and y1 <= w.center[1] < y2]

    def text(self, box):
        return joined(self.words_in(box))

    def patch(self, box):
        x1, y1, x2, y2 = box
        return self.gray[y1:y2, x1:x2]

    def packed_ocr(self, boxes, scale=3, isolate=False):
        """Read several enhanced crops in a single OCR operation."""
        padding = 22
        crops = []
        for box in boxes:
            crop = self.image.crop(box).convert("L")
            height_scale = scale
            if isolate:
                # The dimmed filter tiles retain the text shape over a moving background.
                data = np.asarray(crop, dtype=float)
                background = (np.median(data[:7], axis=0) + np.median(data[-7:], axis=0)) / 2
                foreground = data[8:-8] - background
                contrast = max(1, np.percentile(foreground, 94))
                crop = Image.fromarray(np.uint8(np.clip(foreground * 255 / contrast, 0, 255)))
                crop = crop.transform(
                    crop.size, Image.Transform.AFFINE,
                    (1, .235, -.235 * crop.height / 2, 0, 1, 0), Image.Resampling.BICUBIC,
                )
                height_scale = scale + 1
            else:
                crop = ImageOps.autocontrast(crop, cutoff=(4, 1))
            crop = ImageOps.invert(crop).resize((crop.width * scale, crop.height * height_scale),
                                               Image.Resampling.BICUBIC)
            crops.append(crop)
        canvas = Image.new("L", (max(crop.width for crop in crops) + 2 * padding,
                                sum(crop.height + padding for crop in crops) + padding), 255)
        intervals = []
        y = padding
        for crop in crops:
            canvas.paste(crop, (padding, y))
            intervals.append((y, y + crop.height))
            y += crop.height + padding
        words = self.ocr.read(canvas)
        return [" ".join(grouped_lines([w for w in words if top <= w.center[1] < bottom], gap=scale * 13))
                for top, bottom in intervals]

    def fill(self, box):
        return float(np.mean(self.patch(box) >= 180))

    def tab(self, tabs):
        return max(tabs, key=lambda tab: np.quantile(self.patch(tabs[tab]), .96))


def read_filters(frame):
    def tile_fill(tile):
        x1, y1, _, y2 = FILTER_TILES[tile]
        return np.median(frame.patch((x1 + 15, y1 + 28, x1 + 56, y2 - 20)))

    selected = max(FILTER_TILES, key=tile_fill)
    subfilter = None
    if selected == "Pricing":
        scores = {label: int((frame.patch((200, y - 12, 252, y + 10)) > 145).sum())
                  for label, (_, y) in PRICE_ROWS.items()}
        best = max(scores, key=scores.get)
        if scores[best] > 55:
            subfilter = best
    elif selected == "Rarity":
        scores = {label: int((frame.patch((412, y-16, 445, y+16)) > 150).sum()
                             + (frame.patch((552, y-16, 591, y+16)) > 150).sum())
                  for label, y in (("upper row", 338), ("lower row", 368))}
        best = max(scores, key=scores.get)
        if scores[best] > 45:
            subfilter = best

    name_box = (116, 354, 319, 386)
    price_boxes = [(243, y - 13, 308, y + 13) for _, y in PRICE_ROWS.values()]
    name, *values = frame.packed_ocr([name_box, *price_boxes])
    alternatives = [name, frame.text(name_box), frame.packed_ocr([(104, 354, 319, 386)], scale=2)[0]]
    name = best_name(alternatives)
    prices = [read_price(text) for text in values]
    if selected == "Rarity" or None in prices:
        # Use the narrow text bands and remove the background alongside each character.
        fallback_boxes = [(120, 349, 306, 384)] + [
            (243, y - 19, 308, y + 16) for _, y in PRICE_ROWS.values()
        ]
        faint_name, *faint_values = frame.packed_ocr(fallback_boxes, scale=4, isolate=True)
        if valid_name(faint_name):
            name = faint_name
        prices = [new if new is not None else previous
                  for new, previous in zip(map(read_price, faint_values), prices)]
    return {"selected_filter": selected, "selected_subfilter": subfilter,
            "player_name": name.title() if name else None,
            "prices": dict(zip((key for key, _ in PRICE_ROWS.values()), prices))}


def valid_name(text):
    return bool(text.strip()) and all(char.isalpha() or char in " '-’." for char in text)


def best_name(candidates):
    names = [name for name in candidates if valid_name(name)]
    if not names:
        return None
    return max(names, key=lambda name: sum(other.casefold() == name.casefold() for other in names))


def read_price(text):
    if "any" in text.lower():
        return "ANY"
    text = re.sub(r"[Oo]", "0", text.strip())
    if not re.fullmatch(r"[0-9][0-9, .]*", text):
        return None
    digits = re.sub(r"\D", "", text)
    return int(digits) if len(digits) >= 3 else None


def read_search_name(frame):
    rows = []
    ys = range(380, 521, 35)
    names = [(405, y-16, 815, y+14) for y in ys]
    ratings = [(835, y-15, 875, y+14) for y in ys]
    if any(frame.words_in(box) for box in ratings):
        text = frame.packed_ocr(names + ratings)
        for i, y in enumerate(ys):
            name = text[i] or frame.text(names[i])
            rating = integer(text[i + len(ys)] or frame.text(ratings[i]))
            if not name or rating is None:
                break
            rows.append({"player_name": name, "overall": rating})
    query = re.sub(r"[^\w ]", "", frame.text((384, 247, 919, 291))).strip("_ ")
    # The result-row highlight adds fill to the text-free area before the rating.
    row_fill = [float(np.median(frame.patch((755, y - 8, 820, y + 8)))) for y in range(380, 521, 35)]
    selected_index = int(np.argmax(row_fill)) + 1
    index = selected_index if selected_index <= len(rows) and max(row_fill) - np.median(row_fill) > 16 else None
    character = None
    if index is None:
        keys = []
        for row in range(2):
            for col in range(13):
                x, y = 384 + 45 * col, 157 + 41 * row
                value = np.median(frame.patch((x - 17, y - 14, x + 17, y + 14)))
                keys.append(value)
        character = chr(ord("A") + int(np.argmax(keys))) if max(keys) - np.median(keys) > 10 else None
    return {"query": query, "selected_character": character, "selected_player_index": index,
            "selected_player_name": rows[index - 1]["player_name"] if index else None,
            "visible_results": rows}


def gold_cards(frame):
    # Card crowns rise above the surrounding row when a card is selected.
    band = frame.rgb[243:305].astype(np.int16)
    gold = (band[:, :, 0] > 145) & (band[:, :, 1] > 115) & (band[:, :, 0] - band[:, :, 2] > 55)
    crowns = np.flatnonzero(gold[:32].sum(axis=0) >= 13)
    if not crowns.size:
        return None
    runs = np.split(crowns, np.flatnonzero(np.diff(crowns) > 4) + 1)
    crown = max(runs, key=len)
    if len(crown) < 43:
        return None
    selected_x = int(round((crown[0] + crown[-1]) / 2))
    filled = np.flatnonzero(gold[49:].sum(axis=0) >= 4)
    if not filled.size:
        return None
    # The visible carousel row has a fixed card pitch at this game viewport size.
    card_count = max(1, round((filled[-1] - filled[0] + 1) / 109))
    approximate_first = (filled[0] + filled[-1]) / 2 - (card_count - 1) * 109 / 2
    selected_index = int(np.clip(round((selected_x - approximate_first) / 109) + 1, 1, card_count))
    return selected_x, selected_index, card_count


def read_carousel(frame, cards):
    page = integer(frame.text((626, 194, 725, 243)))
    if cards is None:
        return {"page_number": page, "selected_player_index": None}
    x, index, card_count = cards
    boxes = [(x - 67, 270, x - 31, 295), (x - 68, 288, x - 28, 316),
             (x - 56, 371, x + 58, 396), (x - 66, 403, x + 67, 416)]
    overall, position, name, stats = frame.packed_ocr(boxes, scale=5)
    if not position:
        position = frame.packed_ocr([boxes[1]], scale=3)[0]
    name = name if valid_name(name) else best_name(
        [frame.text(boxes[2]), frame.packed_ocr([boxes[2]], scale=3)[0]]
    )
    card = {"card_name": name, "overall": integer(overall), "position": position.upper().replace("COM", "CDM")}
    numbers = re.findall(r"(?<!\d)\d{2}(?!\d)", stats)
    if len(numbers) != len(CARD_STATS):
        boxes = [(x+offset-11, 402, x+offset+11, 417) for offset in (-54, -32, -11, 11, 33, 54)]
        numbers = frame.packed_ocr(boxes, scale=5)
    card.update({key: integer(value) for key, value in zip(CARD_STATS, numbers)})
    time = frame.text((645, 563, 826, 599))
    time = re.sub(r"(?<=Mins)(?=\d)|(?<=\d)(?=Secs)", " ", time, flags=re.I)
    time = re.sub(r"\bmins\b", "Mins", time, flags=re.I)
    time = re.sub(r"\bsecs\b", "Secs", time, flags=re.I)
    time = re.sub(r"\bexpired\b", "Expired", time, flags=re.I)
    indicator = frame.rgb[565:607, 846:889].astype(np.int16)
    checked = bool(np.sum((indicator[:, :, 1] - indicator[:, :, 0] > 45) &
                          (indicator[:, :, 1] > 95) & (indicator[:, :, 1] - indicator[:, :, 2] > 24)) > 30)
    return {"page_number": page, "selected_player_index": index,
            "visible_card_count": card_count,
            "selected_player": card,
            "listing": {"start_price": integer(frame.text((750, 468, 817, 500))),
                        "current_bid": integer(frame.text((750, 500, 817, 532))),
                        "buy_now_price": integer(frame.text((750, 532, 817, 564))),
                        "time_remaining": time, "green_checkmark": checked}}


def read_bid(frame):
    ys = (276, 324, 372, 420)
    selected = max(range(4), key=lambda i: np.median(frame.patch((710, ys[i] - 8, 900, ys[i] + 8))))
    return {"selected_option": BID_OPTIONS[selected], "options": BID_OPTIONS,
            "bid": integer(frame.text((1080, 252, 1172, 295))),
            "buy_now_price": integer(frame.text((1080, 300, 1172, 344)))}


def read_confirmation(frame):
    message = " ".join(grouped_lines(frame.words_in((290, 223, 989, 362)), gap=19))
    message = re.sub(r"\s+([?.!,])", r"\1", message)
    # The message height determines the position of the button stack.
    success = "acquisition" in message.lower()
    centers = (423, 476) if success else (402, 456)
    options = []
    scores = []
    for y in centers:
        words = frame.words_in((530, y - 20, 751, y + 20))
        options.append(joined([w for w in words if len(w.text) > 1]))
        scores.append(frame.fill((610, y - 15, 670, y + 15)))
    if any(not option for option in options):
        recovered = frame.packed_ocr([(570 if success else 602, y - 14, 725 if success else 675, y + 16) for y in centers])
        options = [option or re.sub(r"^(?:o|a|@|0)\s+", "", text, flags=re.I)
                   for option, text in zip(options, recovered)]
    return {"message": message, "options": options, "selected_option": options[int(np.argmax(scores))]}


def other_confirmation(frame):
    """Find a centered question followed by a vertical stack of option labels."""
    header = frame.words_in((290, 223, 989, 362))
    lines = word_lines(header, gap=19)
    if not lines or "?" not in joined(lines[-1]):
        return None
    last_y = max(w.y + w.h for w in lines[-1])
    start = int(last_y) + 10
    rows = word_lines(frame.words_in((485, start, 797, 570)), gap=16)
    buttons = []
    for row in rows:
        words = [word for word in row if len(word.text) > 1]
        if not words:
            continue
        x1 = min(w.x for w in words)
        x2 = max(w.x + w.w for w in words)
        if abs((x1 + x2) / 2 - 640) > 32:
            continue
        y = int(np.mean([w.center[1] for w in words]))
        box = (int(x1) - 25, y - 21, int(x2) + 25, y + 21)
        buttons.append((joined(words), box, frame.fill(box)))
    if len(buttons) < 2:
        return None
    label, box, fill = max(buttons, key=lambda button: button[2])
    if fill < .30:
        return None
    fields = {"message": " ".join(joined(line) for line in lines),
              "options": [label for label, _, _ in buttons], "selected_option": label}
    regions = {"selected_control": box, "message": (290, 223, 989, start - 10),
               "options": (485, start, 797, 570)}
    return {"category": "yes or no", "fields": fields, "regions": regions}


def read_items(frame):
    labels = [word for word in frame.words if word.x < 130 and word.text.lower() in ("keep", "quick")]
    keep_y = next((word.center[1] for word in labels if word.text.lower() == "keep"), 226)
    quick_y = next((word.center[1] for word in labels if word.text.lower() == "quick"), 312)
    def item_count(y):
        text = frame.text((1025, y - 18, 1150, y + 18))
        match = re.search(r"([0-9]+|o)\s*items?", text, re.I)
        return integer(match.group(1)) if match else None

    keep, quick = item_count(keep_y), item_count(quick_y)
    coins = integer(frame.text((780, quick_y-18, 900, quick_y+18)))
    fields = {"highlighted_section": "Quick Sell Now" if quick_y < 400 else "Keep Items",
              "keep_item_count": keep or 0, "quick_sell_item_count": quick or 0,
              "quick_sell_coins": coins or 0}
    message = frame.text((365, 229, 1040, 278))
    if "quick sell these" in message.lower():
        fields.update(message=message, options=["Quick Sell Items", "Cancel"])
    return fields


def detected_regions(category, fields, cards):
    """Return control and OCR regions in the normalized viewport."""
    if category == "main_page":
        return {"selected_control": MAIN_TABS[fields["active_tab"]], "tab_bar": (172, 37, 814, 77)}
    if category == "transfer_market_landing":
        return {"selected_control": TRANSFER_TABS[fields["active_tab"]], "tab_bar": (285, 37, 702, 77)}
    if category == "player_search_filters":
        result = {"selected_control": FILTER_TILES[fields["selected_filter"]],
                  "player_name": (83, 351, 342, 388), "prices": (80, 442, 343, 604)}
        subfilter = fields["selected_subfilter"]
        if subfilter in PRICE_ROWS:
            _, y = PRICE_ROWS[subfilter]
            result["selected_subfilter"] = (83, y - 15, 343, y + 15)
        elif subfilter in ("upper row", "lower row"):
            y = 322 if subfilter == "upper row" else 354
            result["selected_subfilter"] = (368, y, 628, y + 32)
        return result
    if category == "search-window":
        result = {"query": (376, 244, 932, 302), "visible_results": (364, 316, 938, 545)}
        if fields["selected_character"]:
            row, col = divmod(ord(fields["selected_character"]) - ord("A"), 13)
            x, y = 384 + 45 * col, 157 + 41 * row
            result["selected_control"] = (x - 21, y - 22, x + 23, y + 22)
        elif fields["selected_player_index"]:
            y = 380 + 35 * (fields["selected_player_index"] - 1)
            result["selected_control"] = (362, y - 18, 931, y + 19)
        return result
    if category == "search_result_carousel" and cards:
        x, _, _ = cards
        return {"selected_control": (x - 71, 249, x + 71, 446),
                "page_number": (621, 199, 710, 240), "listing": (449, 463, 830, 597)}
    if category == "bid_dialog":
        y = 248 + 48 * BID_OPTIONS.index(fields["selected_option"])
        return {"selected_control": (443, y, 1184, y + 48), "options": (443, 247, 1184, 444)}
    if category == "yes or no":
        success = "acquisition" in fields["message"].lower()
        top, bottom = (423, 476) if success else (402, 456)
        y = top if fields["selected_option"] == fields["options"][0] else bottom
        half_width = 98 if success and y == bottom else 45
        return {"selected_control": (640 - half_width, y - 23, 640 + half_width, y + 23),
                "message": (290, 223, 989, 362), "options": (530, top - 23, 751, bottom + 23)}
    if category == "live search result":
        y = 279 if fields["highlighted_section"] == "Quick Sell Now" else 187
        result = {"highlighted_section": (71, y, 1209, y + 330)}
        if "message" in fields:
            result.update(message=(71, 225, 1209, 280), options=(30, 681, 263, 707))
        return result
    return {}


def detect(source, ocr, viewport_box=None):
    """Return a screen category and structured fields from one PIL image."""
    frame = Frame(source, ocr, viewport_box)
    cards = None
    top = cleaned(frame.text((84, 37, 824, 78)))
    centered = cleaned(" ".join(grouped_lines(frame.words_in((285, 226, 995, 353)), gap=19)))
    if "doyouwant" in centered or "acquisitionwas" in centered:
        category, fields = "yes or no", read_confirmation(frame)
    elif "quicksellthese" in centered or "sendtotransferlist" in cleaned(frame.text((70, 105, 400, 155))):
        category, fields = "live search result", read_items(frame)
    elif "biddingoptions" in cleaned(frame.text((712, 190, 956, 244))):
        category, fields = "bid_dialog", read_bid(frame)
    elif "playername" in cleaned(frame.text((391, 312, 523, 351))) and "overall" in cleaned(frame.text((813, 312, 930, 351))):
        category, fields = "search-window", read_search_name(frame)
    elif "startprice" in cleaned(frame.text((450, 455, 590, 502))) and "buy" in cleaned(frame.text((450, 520, 590, 563))):
        cards = gold_cards(frame)
        category, fields = "search_result_carousel", read_carousel(frame, cards)
    elif "pricing" in cleaned(frame.text((151, 386, 266, 435))) and (
            "position" in cleaned(frame.text((714, 181, 842, 228))) or "searchplayers" in top or "searchconsumables" in top):
        category, fields = "player_search_filters", read_filters(frame)
    elif "transfermarket" in top and "transfermarket" in cleaned(frame.text((139, 158, 366, 212))):
        category, fields = "transfer_market_landing", {"active_tab": frame.tab(TRANSFER_TABS)}
    elif top.startswith("main") and any(cleaned(tab) in top for tab in MAIN_TABS):
        category, fields = "main_page", {"active_tab": frame.tab(MAIN_TABS)}
    else:
        return other_confirmation(frame) or {"category": "unknown", "fields": {}, "regions": {}}
    return {"category": category, "fields": fields, "regions": detected_regions(category, fields, cards)}


def differences(expected, actual, prefix="", fold_accents=False):
    """Compare every annotated field, tolerating case differences from OCR."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key, value in expected.items():
            yield from differences(value, actual.get(key), f"{prefix}.{key}" if prefix else key, fold_accents)
    elif isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        for index, (left, right) in enumerate(zip(expected, actual)):
            yield from differences(left, right, f"{prefix}[{index}]", fold_accents)
    elif isinstance(expected, str) and isinstance(actual, str) and expected.casefold() == actual.casefold():
        return
    elif fold_accents and prefix.endswith("player_name") and isinstance(expected, str) and isinstance(actual, str):
        if accent_fold(expected) != accent_fold(actual):
            yield {"field": prefix, "expected": expected, "actual": actual}
    elif expected != actual:
        yield {"field": prefix, "expected": expected, "actual": actual}


def accent_fold(text):
    return "".join(char for char in unicodedata.normalize("NFD", text.casefold())
                   if not unicodedata.combining(char))


def intersection_over_union(left, right):
    if not left or not right:
        return 0
    a, b, c, d = left
    x, y, w, h = right
    intersection = max(0, min(c, w) - max(a, x)) * max(0, min(d, h) - max(b, y))
    return intersection / ((c - a) * (d - b) + (w - x) * (h - y) - intersection)


def evaluate(manifest_path, ocr):
    rows = json.loads(manifest_path.read_text(encoding="utf-8"))["frames"]
    counts = defaultdict(Counter)
    failures = []
    for row in rows:
        with Image.open(manifest_path.parent / row["path"]) as image:
            result = detect(image, ocr)
        expected = {"category": row["category"], "fields": row["expected"]}
        errors = list(differences(expected, result))
        folded = list(differences(expected, result, fold_accents=True))
        count = counts[row["category"]]
        count["frames"] += 1
        count["category_correct"] += result["category"] == row["category"]
        count["all_fields_correct"] += not errors
        count["all_fields_correct_accent_folded"] += not folded
        region = "highlighted_section" if row["category"] == "live search result" else "selected_control"
        if region in row["regions"]:
            count["control_regions"] += 1
            count["control_iou_at_least_0_5"] += intersection_over_union(
                row["regions"].get(region), result["regions"].get(region)
            ) >= .5
        if errors:
            failures.append({"path": row["path"], "differences": errors})
    return {"categories": counts, "failures": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="PNG screenshot to classify and read")
    source.add_argument("--manifest", type=Path, help="Evaluate a labeled frame manifest")
    parser.add_argument("--viewport", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                        help="Override the game viewport for a desktop capture")
    args = parser.parse_args()
    if args.viewport and not args.image:
        parser.error("--viewport requires --image")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    with WindowsOCR() as ocr:
        if args.image:
            with Image.open(args.image) as image:
                result = detect(image, ocr, args.viewport)
        else:
            result = evaluate(args.manifest, ocr)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(bool(result.get("failures")))


if __name__ == "__main__":
    raise SystemExit(main())
