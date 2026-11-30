"""Add tagged synthetic everyday pairs to a prepared Tatoeba corpus."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import unicodedata

from prepare_everyday_translation import clean

DIGITS = str.maketrans("0123456789", "០១២៣៤៥៦៧៨៩")


def terms(block):
    return [tuple(line.split("|")) for line in block.strip().splitlines()]


PLACES = terms("""
the market|ផ្សារ
the school|សាលារៀន
the hospital|មន្ទីរពេទ្យ
the pharmacy|ឱសថស្ថាន
the bank|ធនាគារ
the bus station|ស្ថានីយឡានក្រុង
the train station|ស្ថានីយរថភ្លើង
the airport|អាកាសយានដ្ឋាន
the hotel|សណ្ឋាគារ
the library|បណ្ណាល័យ
the museum|សារមន្ទីរ
the park|សួនច្បារ
the post office|ការិយាល័យប្រៃសណីយ៍
the bookshop|ហាងលក់សៀវភៅ
the supermarket|ផ្សារទំនើប
the police station|ប៉ុស្តិ៍នគរបាល
the restaurant|ភោជនីយដ្ឋាន
the café|ហាងកាហ្វេ
the bridge|ស្ពាន
the pagoda|វត្ត
Phnom Penh|ភ្នំពេញ
Siem Reap|សៀមរាប
Battambang|បាត់ដំបង
Kampot|កំពត
Kep|កែប
Kampong Cham|កំពង់ចាម
""")
ITEMS = terms("""
tickets|សំបុត្រ
books|សៀវភៅ
pens|ប៊ិច
pencils|ខ្មៅដៃ
notebooks|សៀវភៅកត់ត្រា
bags|កាបូប
hats|មួក
shirts|អាវ
boxes|ប្រអប់
umbrellas|ឆ័ត្រ
towels|កន្សែង
cups|ពែង
plates|ចាន
bottles|ដប
chairs|កៅអី
spoons|ស្លាបព្រា
keys|កូនសោ
combs|សិតសក់
baskets|កន្ត្រក
lamps|ចង្កៀង
toothbrushes|ច្រាសដុសធ្មេញ
calendars|ប្រតិទិន
""")
FOODS = terms("""
fried rice|បាយឆា
chicken rice|បាយមាន់
noodle soup|គុយទាវ
fried noodles|មីឆា
rice porridge|បបរ
fish soup|សម្លត្រី
vegetable soup|សម្លបន្លែ
grilled chicken|មាន់អាំង
grilled fish|ត្រីអាំង
chicken soup|ស៊ុបមាន់
sticky rice|បាយដំណើប
fried eggs|ស៊ុតចៀន
curry|ការី
salad|ញាំ
beef soup|ស៊ុបសាច់គោ
fried chicken|មាន់បំពង
""")
PEOPLE = terms("""
I|ខ្ញុំ
We|ពួកយើង
They|ពួកគេ
Dara|ដារ៉ា
Sophea|សុភា
Bopha|បុប្ផា
Vanna|វណ្ណា
Sokha|សុខា
Maly|ម៉ាលី
Rith|រិទ្ធ
Srey Mom|ស្រីមុំ
Bora|បូរ៉ា
""")
TIMES = terms("""
today|ថ្ងៃនេះ
tomorrow|ថ្ងៃស្អែក
tonight|យប់នេះ
this morning|ព្រឹកនេះ
this afternoon|រសៀលនេះ
this evening|ល្ងាចនេះ
on Monday|នៅថ្ងៃចន្ទ
on Friday|នៅថ្ងៃសុក្រ
""")


def hash_key(key):
    return hashlib.sha256(key.encode()).hexdigest()


def pair(en, km, domain, group, negation=None, places=()):
    return {
        "en": clean(en), "km": clean(km), "domain": domain, "group": domain + ":" + group,
        "origin": "synthetic",
        "checks": {
            "negation": negation,
            "places": {
                "en": [en.removeprefix("the ") for en, _ in places],
                "km": [km for _, km in places],
            },
        },
    }


def synthetic_pairs():
    for a, (place, location) in enumerate(PLACES):
        for b, (landmark, reference) in enumerate(PLACES):
            if a == b:
                continue
            landmarks = (PLACES[a], PLACES[b])
            key = f"{min(a, b)}:{max(a, b)}"
            for en, km, negation in (
                (f"Is {place} near {landmark}?", f"តើ{location}នៅជិត{reference}ទេ?", None),
                (f"{place.capitalize() if place.startswith('the ') else place} is not near {landmark}.",
                 f"{location}មិននៅជិត{reference}ទេ។", True),
                (f"How do I get to {place} from {landmark}?", f"តើខ្ញុំត្រូវទៅ{location}ពី{reference}ដោយរបៀបណា?", None),
            ):
                yield pair(en, km, "directions", key, negation, landmarks)
    for i, (item, product) in enumerate(ITEMS):
        for n in range(2, 21):
            count = str(n).translate(DIGITS)
            for en, km, negation in (
                (f"I need {n} {item}.", f"ខ្ញុំត្រូវការ{product} {count}។", False),
                (f"I don't need {n} {item}.", f"ខ្ញុំមិនត្រូវការ{product} {count}ទេ។", True),
                (f"Do you have {n} {item}?", f"តើអ្នកមាន{product} {count}ទេ?", None),
            ):
                yield pair(en, km, "shopping", f"{i}:{n}", negation)
    for i, (dish, food) in enumerate(FOODS):
        for n in range(2, 13):
            count = str(n).translate(DIGITS)
            for en, km, negation in (
                (f"I'd like {n} servings of {dish}.", f"ខ្ញុំសុំ{food} {count} ចាន។", False),
                (f"I don't want {n} servings of {dish}.", f"ខ្ញុំមិនចង់បាន{food} {count} ចានទេ។", True),
                (f"Can I order {n} servings of {dish}?", f"តើខ្ញុំអាចកម្មង់{food} {count} ចានបានទេ?", None),
            ):
                yield pair(en, km, "food", f"{i}:{n}", negation)
    for i, (person, actor) in enumerate(PEOPLE):
        for j, (place, location) in enumerate(PLACES):
            for when, time in TIMES:
                for en, km, negation in (
                    (f"{person} will go to {place} {when}.", f"{actor}នឹងទៅ{location}{time}។", False),
                    (f"{person} won't go to {place} {when}.", f"{actor}នឹងមិនទៅ{location}{time}ទេ។", True),
                ):
                    yield pair(en, km, "daily", f"{i}:{j}", negation, (PLACES[j],))


def normalized(text):
    return "".join(
        c for c in clean(text).casefold().translate(DIGITS)
        if unicodedata.category(c)[0] in "LMN"
    )


def expand(real_rows):
    rows = list(real_rows)
    seen = {lang: {normalized(row[lang]) for row in rows} for lang in ("en", "km")}
    by_domain = defaultdict(list)
    for row in synthetic_pairs():
        keys = {lang: normalized(row[lang]) for lang in seen}
        if any(key in seen[lang] for lang, key in keys.items()):
            continue
        for lang, key in keys.items():
            seen[lang].add(key)
        by_domain[row["domain"]].append(row)

    test = []
    train = []
    validation = []
    for candidates in by_domain.values():
        groups = defaultdict(list)
        for row in candidates:
            groups[row["group"]].append(row)
        ordered = sorted(groups, key=hash_key)
        for i, group in enumerate(ordered[:25]):
            options = sorted(groups[group], key=lambda row: hash_key(row["en"]))
            test.append(dict(options[i % len(options)], split="test"))
        for group in ordered[25:45]:
            validation.append(dict(min(groups[group], key=lambda row: hash_key(row["en"])), split="validation"))
        train.extend(row for group in ordered[45:] for row in groups[group])

    count = sum(row["split"] == "train" for row in rows)
    train = sorted(train, key=lambda row: hash_key(row["en"]))[:max(0, 5000 - count)]
    return rows + [dict(row, split="train") for row in train] + validation + test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.original.open(encoding="utf-8") as source:
        rows = expand(json.loads(line) for line in source)
    with args.output.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
