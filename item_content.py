"""
item_content.py
Adds text descriptions to items, and introduces ONE brand-new item
with ZERO ratings -- the cold-start test case.
"""
import pandas as pd

GENRE_DESCRIPTION_TEMPLATES = {
    "Action": [
        "high octane chase sequences explosive stunts relentless combat",
        "gritty fight scenes intense battles adrenaline packed action",
        "explosive set pieces daring heists nonstop physical combat",
        "war torn battlefield soldiers explosive combat mission",
        "car chase gunfight showdown intense action thriller",
        "martial arts combat tournament fight choreography intense",
        "military special forces explosive rescue mission combat",
        "superhero battle city destruction explosive action showdown",
    ],
    "Romance": [
        "heartfelt love story tender emotional connection couple",
        "slow burn romance wedding proposal emotional relationship",
        "second chance love letters heartfelt reunion romance",
        "forbidden love families divided emotional romance story",
        "childhood sweethearts reunited tender romantic relationship",
        "workplace romance slow burn tender emotional connection",
        "long distance love letters emotional heartfelt reunion",
        "arranged marriage falling love tender emotional story",
    ],
    "SciFi": [
        "distant galaxy spaceship alien contact futuristic technology",
        "artificial intelligence robots dystopian future technology",
        "time travel paradox quantum physics futuristic science",
        "space exploration alien planet futuristic starship crew",
        "cyberpunk dystopian future artificial intelligence hacking",
        "parallel universe multiverse quantum physics time travel",
        "genetic engineering future society dystopian technology",
        "interstellar mission spaceship crew alien discovery",
    ],
    "Comedy": [
        "hilarious mishaps slapstick comedy friends misadventure",
        "witty banter awkward situations comedic timing laughs",
        "wedding disaster comedy chaos hilarious misunderstanding",
        "office comedy workplace hijinks funny coworkers chaos",
        "road trip comedy misadventure hilarious friends chaos",
        "family reunion comedy chaos hilarious misunderstandings",
        "buddy comedy mismatched friends hilarious adventure",
        "satire parody hilarious commentary comedic absurd situations",
    ],
}


def build_item_descriptions(items_df: pd.DataFrame) -> pd.DataFrame:
    items_df = items_df.copy()
    descriptions = []
    genre_counters = {g: 0 for g in GENRE_DESCRIPTION_TEMPLATES}
    for _, row in items_df.iterrows():
        genre = row["genre"]
        idx = genre_counters[genre] % len(GENRE_DESCRIPTION_TEMPLATES[genre])
        descriptions.append(GENRE_DESCRIPTION_TEMPLATES[genre][idx])
        genre_counters[genre] += 1
    items_df["description"] = descriptions
    return items_df


def add_cold_start_item(items_df: pd.DataFrame, ratings_df: pd.DataFrame):
    import numpy as np
    new_item_id = "SciFi_NEW"
    new_row = pd.DataFrame([{
        "item_id": new_item_id, "genre": "SciFi",
        "description": "quantum spaceship alien contact futuristic artificial intelligence discovery"
    }])
    items_df_with_new = pd.concat([items_df, new_row], ignore_index=True)

    ratings_df_with_new = ratings_df.copy()
    ratings_df_with_new[new_item_id] = np.nan

    return items_df_with_new, ratings_df_with_new, new_item_id